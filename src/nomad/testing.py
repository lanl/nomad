"""Reusable pytest contract tests for :class:`TorchModuleTool` adapters.

Import this module only in test suites; it requires
`pytest <https://docs.pytest.org>`_.

Setup
-----
In your adapter's Python project, install Nomad and add pytest to a test
dependency group with `uv <https://docs.astral.sh/uv/>`_::

    uv add nomad-scifm
    uv add --group test pytest

Create ``test/test_model_tool.py``. Import your adapter and its input schema,
then provide a checkpoint directory and a few representative inputs::

    from pathlib import Path

    import pytest

    from my_pkg.mcp import MyModelInput, MyModelTool
    from nomad.testing import TorchModuleToolTests


    class TestMyModelTool(TorchModuleToolTests):
        tool_class = MyModelTool

        @pytest.fixture
        def model_directory(self) -> Path:
            return Path("models/my-model")

        @pytest.fixture
        def inputs(self) -> list[MyModelInput]:
            return [MyModelInput(molecule="C"), MyModelInput(molecule="CC")]

Run the inherited checks with ``uv run --group test pytest test/test_model_tool.py``.
For hosted checkpoints, return ``RepoSpec.parse(spec).pull()`` using
:class:`nomad.hub.RepoSpec`. See :doc:`/guides/testing` for custom tests, mocking,
reference predictions, and a complete hosted MIST example.
"""

from __future__ import annotations

import inspect
import math
import random
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import Mock

import pytest
import torch
from pydantic import BaseModel

from . import fm_base_tool
from .fm_base_tool import TorchModuleTool


def tensors(value: Any) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield ``(path, tensor)`` pairs from nested containers and instance state.

    Track identity so shared references and cycles are safe. Instance dictionaries
    and slots cover Pydantic models, dataclasses, and ordinary Python objects.
    Properties are not evaluated. Paths identify each tensor for diagnostics::

        for path, tensor in tensors(model_inputs):
            assert tensor.is_floating_point(), f"{path} must be floating-point"
    """
    pending = [("value", value)]
    seen: set[int] = set()
    while pending:
        path, item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, torch.Tensor):
            yield path, item
            continue
        if isinstance(item, (str, bytes, bytearray, type)):
            continue
        if isinstance(item, Mapping):
            for key, child in item.items():
                pending.extend(((f"{path}.key", key), (f"{path}[{key!r}]", child)))
        elif isinstance(item, (Sequence, Set)):
            pending.extend((f"{path}[{i}]", child) for i, child in enumerate(item))
        if hasattr(item, "__dict__"):
            pending.extend(
                (f"{path}.{name}", child) for name, child in vars(item).items()
            )
        for cls in type(item).__mro__:
            slots = cls.__dict__.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for name in slots:
                if name in {"__dict__", "__weakref__"}:
                    continue
                if name.startswith("__") and not name.endswith("__"):
                    name = f"_{cls.__name__.lstrip('_')}{name}"
                if hasattr(item, name):
                    pending.append((f"{path}.{name}", getattr(item, name)))


def assert_device(value: Any, allowed_devices: list[torch.device]) -> None:
    """Assert every nested tensor is on one of the explicitly allowed devices.

    Walk ``value`` using :func:`tensors` and report the path of any misplaced
    tensor. Unindexed devices such as ``torch.device("cuda")`` resolve to the
    current device. CPU is allowed only when explicitly included::

        assert_device(model_inputs, [device, torch.device("cpu")])
    """
    # Resolve unindexed devices such as "cuda" to a concrete device.
    allowed = tuple(
        dict.fromkeys(
            torch.empty(0, device=device).device for device in allowed_devices
        )
    )
    description = " or ".join(str(device) for device in allowed) or "one of []"
    for path, tensor in tensors(value):
        assert tensor.device in allowed, (
            f"{path}: expected tensor on {description}, got {tensor.device}"
        )


def _test_devices() -> list[torch.device]:
    devices = [torch.device("cpu"), torch.device("meta")]
    accelerator = torch.accelerator.current_accelerator(check_available=True)
    if accelerator is not None:
        devices.extend(
            torch.device(accelerator.type, index)
            for index in range(min(2, torch.accelerator.device_count()))
        )
    return devices


def _assert_equal(actual: Any, expected: Any) -> None:
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, check_device=False)
    elif isinstance(expected, BaseModel):
        assert isinstance(actual, type(expected))
        for name in type(expected).model_fields:
            _assert_equal(getattr(actual, name), getattr(expected, name))
        _assert_equal(actual.model_extra, expected.model_extra)
    elif isinstance(expected, Mapping):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for result, reference in zip(actual, expected, strict=True):
            _assert_equal(result, reference)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected), (
            f"Expected {expected!r}, got {actual!r}"
        )
    else:
        assert actual == expected, f"Expected {expected!r}, got {actual!r}"


class TorchModuleToolTests:
    """Reusable pytest checks for :class:`~nomad.fm_base_tool.TorchModuleTool`.

    Subclass with a ``Test``-prefixed name, set :attr:`tool_class`, and override
    the :meth:`model_directory` and :meth:`inputs` fixtures using :func:`pytest.fixture`.
    Optionally provide
    :meth:`outputs` for reference predictions. See the
    :doc:`model builder guide </guides/model-builder>` for a minimal suite.

    The inherited tests validate configuration, independent model loading,
    input/output schema types, individual and batched predictions, and tensor
    placement. Pipeline tests use :meth:`assert_pipeline` to run ``preprocess`` →
    ``_forward`` → ``postprocess`` under ``torch.inference_mode()``. They require
    Pydantic schemas, one result per input, and results matching ``output_schema``.
    Supplied reference values
    are compared with :meth:`assert_output_equal`. Model calls are recorded by
    :meth:`mock_fm`; pipeline tests check that the model was invoked.

    Each input generates an :meth:`obs` case. Batch fixtures sample randomly
    with replacement using a fixed seed, preserving input/output pairs and
    copying repeated examples independently. :attr:`batch_sizes` controls the
    sizes. :meth:`test_configuration` reports invalid settings together;
    cases that cannot be generated are skipped with a pointer to that test.

    Nomad's default device is patched to CPU for each test. Transfer tests move
    a fresh tool to each :meth:`device` before checking it. Tensor checks allow
    ``tool.device`` or CPU throughout nested containers and objects; the CPU
    pipeline test permits only CPU tensors. Unsupported meta operations are
    skipped through :meth:`skip_meta_failures`, while CPU and available
    accelerator cases exercise real values.

    Override :meth:`fm_forward` to replace model computation. Its default calls
    the original method. Set :attr:`forward_modes` to ``["real", "mock"]`` to
    exercise both the original method and your override; both record calls.

    Custom tests can use :meth:`obs`, :meth:`input_batched`, :meth:`obs_batched`,
    :meth:`device`, :meth:`tool`, and :meth:`mock_fm`, along with the module-level
    :func:`tensors` and :func:`assert_device` helpers.
    """

    #: Adapter subclass to load and test.
    tool_class: ClassVar[type[TorchModuleTool]]
    #: Largest batch to test; must be a positive integer, excluding booleans.
    max_batch_size: ClassVar[int] = 2
    #: Nonempty list of absolute integer sizes or finite float fractions in
    #: ``(0, 1]`` of ``max_batch_size``, rounded up. Resolved sizes must be between
    #: 1 and the maximum; duplicates run once. For a maximum of 5, the default
    #: ``[1, 0.5, 1.0]`` tests sizes 1, 3, and 5.
    batch_sizes: ClassVar[list[int | float]] = [1, 0.5, 1.0]
    #: Model method to wrap. ``forward`` intercepts ``tool.fm(...)``; use e.g.
    #: ``"predict_batch"`` for adapters that call that method instead.
    fm_forward_method: ClassVar[str] = "forward"
    #: Modes for tests using ``mock_fm``: ``"real"`` calls the original method,
    #: ``"mock"`` calls the overridable ``fm_forward`` hook. Both record calls.
    #: Defaults to the hook, which delegates to the original unless overridden.
    forward_modes: ClassVar[list[str]] = ["mock"]

    @pytest.fixture
    def model_directory(self) -> Path:
        """Return an existing local checkpoint directory as a :class:`~pathlib.Path`.

        Override this fixture for your model. It runs at test setup and may
        depend on other fixtures, such as ``tmp_path``. The :meth:`tool` fixture
        passes its string path to ``from_pretrained``.

        For hosted models, :class:`nomad.hub.RepoSpec` resolves a supported
        model source and downloads or reuses its cached directory::

            return RepoSpec.parse("hf://organization/model@revision").pull()
        """
        raise NotImplementedError("Override the model_directory fixture")

    @pytest.fixture
    def inputs(self) -> list[BaseModel]:
        """Return a nonempty list of ``args_schema`` instances in a stable order.

        Override with a simple fixture method taking only ``self``. Its
        underlying function is also called during collection to count examples,
        before other fixtures run. Avoid fixture dependencies, downloads, model
        loading, and other side effects. Keep its results deterministic.
        """
        raise NotImplementedError("Override the inputs fixture")

    @pytest.fixture
    def outputs(self) -> list[BaseModel] | None:
        """Optionally return one ``output_schema`` instance per input, in order.

        This fixture runs at test setup and may depend on other fixtures.
        Omit it or return ``None`` when reference predictions are unavailable;
        observations then contain ``None`` references and skip value comparisons.
        Pipeline, schema, and device checks still run.

        For example, with two inputs and known model scores::

            @pytest.fixture
            def outputs(self):
                return [MyModelOutput(score=0.25), MyModelOutput(score=0.75)]

        Override :meth:`assert_output_equal` to customize comparisons.
        """
        return None

    def _input_count(self) -> int:
        function = inspect.unwrap(type(self).inputs)
        if list(inspect.signature(function).parameters) != ["self"]:
            raise pytest.UsageError(
                "inputs must be a simple fixture method taking only self; "
                "pytest needs its example count during collection"
            )
        examples = function(self)
        if not isinstance(examples, list) or not examples:
            raise pytest.UsageError("inputs must return a nonempty list")
        return len(examples)

    def _batch_sizes(self) -> list[int]:
        if type(self.max_batch_size) is not int or self.max_batch_size < 1:
            raise pytest.UsageError("max_batch_size must be a positive integer")
        if not isinstance(self.batch_sizes, list) or not self.batch_sizes:
            raise pytest.UsageError("batch_sizes must be a nonempty list")
        sizes = []
        for size in self.batch_sizes:
            if type(size) is float and math.isfinite(size) and 0 < size <= 1:
                size = math.ceil(size * self.max_batch_size)
            elif type(size) is not int:
                raise pytest.UsageError(
                    "batch_sizes must contain positive integers or fractions in (0, 1]"
                )
            if not 1 <= size <= self.max_batch_size:
                raise pytest.UsageError(
                    "batch_sizes must be between 1 and max_batch_size"
                )
            if size not in sizes:
                sizes.append(size)
        return sizes

    def _forward_modes(self) -> list[str]:
        if not isinstance(self.forward_modes, list) or not self.forward_modes:
            raise pytest.UsageError("forward_modes must be a nonempty list")
        if any(
            not isinstance(mode, str) or mode not in ("real", "mock")
            for mode in self.forward_modes
        ):
            raise pytest.UsageError('forward_modes must contain only "real" or "mock"')
        return list(dict.fromkeys(self.forward_modes))

    def pytest_generate_tests(self, metafunc: pytest.Metafunc) -> None:
        """Parameterize observations, batch sizes, transfer devices, and forward modes.

        Generate one :meth:`obs` case per input, one batch case per distinct
        resolved size, and CPU, meta, and up to two accelerator cases for
        :meth:`device`. Tests using :meth:`mock_fm` run for each :attr:`forward_modes`
        entry. Invalid example counts, batch sizes, or forward modes produce a
        skipped placeholder so :meth:`test_configuration` can report the error.
        """
        if "obs" in metafunc.fixturenames:
            try:
                parameters = [
                    pytest.param(index, id=f"obs-{index}")
                    for index in range(self._input_count())
                ]
            except pytest.UsageError as error:
                parameters = [self._invalid_configuration(error)]
            metafunc.parametrize("obs", parameters, indirect=True)
        if "_batch_indices" in metafunc.fixturenames:
            try:
                parameters = [
                    pytest.param(size, id=f"batch-{size}")
                    for size in self._batch_sizes()
                ]
            except pytest.UsageError as error:
                parameters = [self._invalid_configuration(error)]
            metafunc.parametrize("_batch_indices", parameters, indirect=True)
        if "device" in metafunc.fixturenames:
            metafunc.parametrize("device", _test_devices(), indirect=True, ids=str)
        if "forward_mode" in metafunc.fixturenames:
            try:
                parameters = [
                    pytest.param(mode, id=f"forward-{mode}")
                    for mode in self._forward_modes()
                ]
            except pytest.UsageError as error:
                if metafunc.function.__name__ == "test_configuration":
                    # Reference fixtures may depend on the mode. Give them a
                    # valid setup value so this test can report invalid settings.
                    parameters = [pytest.param("real", id="invalid-configuration")]
                else:
                    parameters = [self._invalid_configuration(error)]
            metafunc.parametrize("forward_mode", parameters, indirect=True)

    @staticmethod
    def _invalid_configuration(error):
        return pytest.param(
            None,
            id="invalid-configuration",
            marks=pytest.mark.skip(reason=f"Fix test_configuration first: {error}"),
        )

    @pytest.fixture(autouse=True)
    def _cpu_default_device(self, monkeypatch):
        """Load on CPU before each test explicitly selects its target device."""
        monkeypatch.setattr(fm_base_tool, "default_device", lambda: torch.device("cpu"))
        # Imported aliases and Pydantic's default factory retain the original
        # function, so patch its accelerator lookup too.
        monkeypatch.setattr(
            fm_base_tool, "current_accelerator", lambda check_available=False: None
        )

    @pytest.fixture
    def device(self, request) -> torch.device:
        """Target CPU, meta, or one of at most two available accelerators.

        CPU and meta cases always run; accelerator cases require available
        hardware. The meta device checks placement without accelerator hardware,
        but has no tensor data. Data-dependent operations may therefore skip
        through :meth:`skip_meta_failures`. Meta tensors cannot simply be copied
        back to CPU, so each case uses a fresh :meth:`tool`.
        """
        return request.param

    @pytest.fixture
    def _observations(self, inputs, outputs):
        assert isinstance(inputs, list) and inputs, "inputs must be a nonempty list"
        if outputs is None:
            outputs = [None] * len(inputs)
        else:
            assert isinstance(outputs, list), "outputs must be a list or None"
            assert len(inputs) == len(outputs), "outputs must have one entry per input"
        return list(zip(inputs, outputs, strict=True))

    @pytest.fixture
    def obs(self, request, _observations) -> tuple[BaseModel, BaseModel | None]:
        """Return a copied ``(input, expected_output)`` pair for every input.

        Each pair is a separate test case. The reference is ``None`` when the
        :meth:`outputs` fixture is omitted.
        """
        return deepcopy(_observations[request.param])

    @pytest.fixture
    def _batch_indices(self, request, _observations):
        return random.Random(request.param).choices(
            range(len(_observations)), k=request.param
        )

    @pytest.fixture
    def obs_batched(
        self, _observations, _batch_indices
    ) -> tuple[list[BaseModel], list[BaseModel | None]]:
        """Return paired ``(inputs, expected_outputs)`` lists for each batch size.

        Sample randomly with replacement to fill each size in :attr:`batch_sizes`,
        using a fixed seed for reproducibility. Repeated examples are independent
        deep copies, so mutating one entry cannot affect another. References are
        ``None`` when :meth:`outputs` is omitted.
        """
        pairs = [deepcopy(_observations[i]) for i in _batch_indices]
        return [pair[0] for pair in pairs], [pair[1] for pair in pairs]

    @pytest.fixture
    def input_batched(self, obs_batched) -> list[BaseModel]:
        """Return the input list from :meth:`obs_batched` for each batch size."""
        return obs_batched[0]

    @pytest.fixture
    def tool(self, model_directory: Path) -> TorchModuleTool:
        """Load a fresh adapter with ``tool_class.from_pretrained(str(model_directory))``.

        No additional keyword arguments are supplied. Each test case receives
        an independent instance, allowing device tests to move its model to meta.
        """
        assert isinstance(model_directory, Path), "model_directory must return a Path"
        assert model_directory.is_dir(), (
            f"Model directory does not exist: {model_directory}"
        )
        assert issubclass(self.tool_class, TorchModuleTool)
        return self.tool_class.from_pretrained(str(model_directory))

    def fm_forward(self, forward: Callable[..., Any], *args, **kwargs) -> Any:
        """Run the model computation, forwarding to the original method by default.

        Override this ordinary method to fake model outputs. ``forward`` is the
        original bound method, so you can call it without recursing into the mock.
        Remaining arguments are exactly those the adapter passes to the model::

            forward_modes = ["real", "mock"]

            def fm_forward(self, forward, x):
                return x.new_zeros((len(x), 1))

        This example runs the inherited pipeline tests with both real inference
        and zero-valued fake predictions. Match your model's return structure,
        batch shape, and device. Reference :meth:`outputs` can depend on the
        :meth:`forward_mode` fixture if predictions differ between modes.

        Mocking computation still loads the model through :meth:`tool`. To avoid
        loading expensive weights, supply a lightweight model through its loader.
        """
        return forward(*args, **kwargs)

    @pytest.fixture
    def forward_mode(self, request) -> str:
        """Return the current ``"real"`` or ``"mock"`` entry in :attr:`forward_modes`.

        Tests requesting this fixture, directly or through another fixture such
        as :meth:`mock_fm`, are parameterized by mode. Each case gets a fresh tool
        and mock.
        """
        return request.param

    @pytest.fixture
    def mock_fm(self, tool, monkeypatch, forward_mode) -> Mock:
        """Wrap the model method and expose its calls as a :class:`~unittest.mock.Mock`.

        Patch :attr:`fm_forward_method` on this test's model instance, retaining
        parameters, buffers, device transfers, and PyTorch call hooks. ``"real"``
        mode calls the original method directly; ``"mock"`` mode delegates to
        :meth:`fm_forward`. Preprocessing and postprocessing remain active.

        Custom tests may inspect ``call_args``, use Mock assertions, or set
        ``return_value`` / ``side_effect`` for a specific case. The fixture
        restores the original method after the test::

            def test_score(self, tool, obs, mock_fm):
                item, _ = obs
                mock_fm.return_value = torch.tensor([[0.25]])
                assert tool(item).score == 0.25
                mock_fm.assert_called()

        The inherited pipeline tests check that the model was invoked without
        constraining how many calls the adapter makes.
        """
        forward = getattr(tool.fm, self.fm_forward_method, None)
        assert callable(forward), (
            f"fm_forward_method must name a callable on tool.fm: "
            f"{self.fm_forward_method!r}"
        )
        wrapped = (
            forward if forward_mode == "real" else partial(self.fm_forward, forward)
        )
        mock = Mock(name=f"fm.{self.fm_forward_method}", wraps=wrapped)
        monkeypatch.setattr(tool.fm, self.fm_forward_method, mock)
        return mock

    def assert_output_equal(self, actual: BaseModel, expected: BaseModel) -> None:
        """Compare reference predictions recursively through models and containers.

        Use :func:`pytest.approx` for floats and ``torch.testing.assert_close`` for
        tensors. Tensor values may match CPU references when the result is on
        an allowed accelerator; device placement is checked separately.
        Override this method for custom tolerances or stochastic predictions.
        """
        _assert_equal(actual, expected)

    @contextmanager
    def skip_meta_failures(self, device: torch.device | None = None) -> Iterator[None]:
        """Skip recognized unsupported meta operations; propagate other failures.

        Meta tensors have no values. Operations such as boolean indexing,
        ``nonzero()``, scalar extraction with ``.item()``, or copying data to CPU
        may raise unsupported-meta errors even for valid adapters. Only those
        recognized errors become :func:`pytest.skip` calls; unrelated exceptions and device
        assertion failures still fail.

        Pass the target device to use the same context for every device. On CPU
        or an accelerator, all exceptions propagate. With ``None`` (the default),
        recognize meta limitations from the exception itself::

            with self.skip_meta_failures(device):
                model_inputs = tool.preprocess(input_batched)

        This context does not move the tool or select its device.
        """
        try:
            yield
        except RuntimeError as error:
            if device is not None and device.type != "meta":
                raise
            message = str(error).lower()
            # PyTorch uses NotImplementedError for missing meta kernels and
            # data-dependent shapes, but RuntimeError for scalar extraction.
            unsupported_meta = isinstance(error, NotImplementedError) and any(
                marker in message
                for marker in (
                    "meta tensor",
                    "'meta' backend",
                    "register_meta function",
                )
            )
            if (
                unsupported_meta
                or message == "tensor.item() cannot be called on meta tensors"
            ):
                pytest.skip(f"Meta operation is unsupported: {error}")
            raise

    def assert_pipeline(self, tool, inputs, expected, mock_fm: Mock) -> None:
        """Run a batch through the adapter and assert its inference contract.

        Pass the :meth:`tool` and :meth:`mock_fm` fixtures, an input list, and
        a paired reference list (use ``None`` entries when references are absent).
        Check Pydantic schema types, tensor placement, that the model was invoked,
        one output per input, and any supplied reference values. Tensor checks
        permit ``tool.device`` or CPU.

        This runs ``preprocess`` → ``_forward`` → ``postprocess`` under
        ``torch.inference_mode()`` and :meth:`skip_meta_failures` with the tool's
        device. Call history remains available on ``mock_fm``;
        use ``reset_mock()`` before checking another pipeline in the same test.
        """
        allowed_devices = [tool.device, torch.device("cpu")]
        assert issubclass(tool.args_schema, BaseModel)
        assert issubclass(tool.output_schema, BaseModel)
        for item in inputs:
            assert isinstance(item, tool.args_schema), (
                "Input does not match args_schema"
            )
        with torch.inference_mode(), self.skip_meta_failures(tool.device):
            model_inputs = tool.preprocess(inputs)
            assert_device(model_inputs, allowed_devices)
            model_output = tool._forward(model_inputs)
            assert_device(model_output, allowed_devices)
            results = list(tool.postprocess(model_output))
            mock_fm.assert_called()
            assert len(results) == len(inputs), (
                "postprocess must return one output per input"
            )
            for result, reference in zip(results, expected, strict=True):
                assert isinstance(result, tool.output_schema), (
                    "Output does not match output_schema"
                )
                assert_device(result, allowed_devices)
                if reference is not None:
                    assert isinstance(reference, tool.output_schema), (
                        "Reference output does not match output_schema"
                    )
                    self.assert_output_equal(result, reference)

    def test_from_pretrained(self, tool):
        """Check that loading returns a ``TorchModuleTool`` of :attr:`tool_class`."""
        assert isinstance(tool, TorchModuleTool)
        assert isinstance(tool, self.tool_class)

    def test_configuration(self, model_directory, inputs, outputs):
        """Report configuration problems together without loading the adapter.

        Validate the tool subclass, existing model directory, nonempty input
        list, Pydantic example types, optional output pairing, ``inputs`` fixture
        signature, batch settings, and forward modes. Pipeline tests subsequently
        check the adapter's specific schema types and model method availability.

        To check setup alone, run::

            uv run --group test pytest test/test_model_tool.py -k test_configuration
        """
        errors = []
        tool_class = getattr(self, "tool_class", None)
        if not isinstance(tool_class, type) or not issubclass(
            tool_class, TorchModuleTool
        ):
            errors.append("tool_class must be a TorchModuleTool subclass")
        for validate in (self._batch_sizes, self._input_count, self._forward_modes):
            try:
                validate()
            except pytest.UsageError as error:
                errors.append(str(error))
        if not isinstance(self.fm_forward_method, str) or not self.fm_forward_method:
            errors.append("fm_forward_method must be a nonempty method name")
        if not callable(self.fm_forward):
            errors.append("fm_forward must be callable")
        if not isinstance(model_directory, Path):
            errors.append("model_directory must return a Path")
        elif not model_directory.is_dir():
            errors.append(f"Model directory does not exist: {model_directory}")
        if not isinstance(inputs, list) or not inputs:
            errors.append("inputs must be a nonempty list")
        elif not all(isinstance(item, BaseModel) for item in inputs):
            errors.append("inputs must contain Pydantic models")
        if outputs is not None:
            if not isinstance(outputs, list):
                errors.append("outputs must be a list or None")
            else:
                if isinstance(inputs, list) and len(outputs) != len(inputs):
                    errors.append("outputs must have one entry per input")
                if not all(isinstance(item, BaseModel) for item in outputs):
                    errors.append("outputs must contain Pydantic models")
        assert not errors, "Invalid test suite configuration:\n- " + "\n- ".join(errors)

    def test_from_pretrained_multiple_times(self, tool, model_directory):
        """Check repeated loading returns distinct tools and distinct ``fm`` models."""
        other = self.tool_class.from_pretrained(str(model_directory))
        assert isinstance(other, TorchModuleTool)
        assert isinstance(other, self.tool_class)
        assert other is not tool, "from_pretrained must return a fresh tool"
        assert other.fm is not tool.fm, (
            "from_pretrained must return an independent model"
        )

    def test_preprocess_device(self, tool, input_batched, device):
        """Move the model and check parameters, buffers, and preprocessed tensors.

        Each tensor must be on :meth:`device` or CPU. Recognized unsupported-meta
        preprocessing operations skip via :meth:`skip_meta_failures`.
        """
        tool.fm = tool.fm.to(device)
        tool.device = device
        allowed_devices = [device, torch.device("cpu")]
        assert_device(
            (list(tool.fm.parameters()), list(tool.fm.buffers())), allowed_devices
        )
        with torch.inference_mode(), self.skip_meta_failures(device):
            model_inputs = tool.preprocess(input_batched)
        assert_device(model_inputs, allowed_devices)

    def test_pipeline(self, tool, obs, mock_fm):
        """Check the pipeline, schema types, placement, and reference for each input."""
        item, expected = obs
        self.assert_pipeline(tool, [item], [expected], mock_fm)

    def test_pipeline_batched(self, tool, obs_batched, mock_fm):
        """Check the pipeline and paired results for each configured batch size."""
        inputs, expected = obs_batched
        self.assert_pipeline(tool, inputs, expected, mock_fm)

    def test_fm_transfer(self, tool, device):
        """Check all tensors in the adapter after moving its model.

        Call ``fm.to(device)``, update ``tool.device``, and walk the whole adapter,
        including caches and state outside ``fm``. Every tensor must be on the
        selected device or CPU. This also checks meta transfers without inference.
        """
        tool.fm = tool.fm.to(device)
        tool.device = device
        assert_device(tool, [device, torch.device("cpu")])

    def test_inference_transfer(self, tool, obs_batched, device, mock_fm):
        """Check the inference pipeline after moving to the selected device.

        Run ``preprocess`` → ``_forward`` → ``postprocess`` and check schema types,
        result counts, and optional reference values. Tensors in model inputs,
        intermediate outputs, and final results may be on ``tool.device`` or CPU.
        Recognized meta limitations skip via :meth:`skip_meta_failures`.
        """
        tool.fm = tool.fm.to(device)
        tool.device = device
        inputs, expected = obs_batched
        self.assert_pipeline(tool, inputs, expected, mock_fm)


__all__ = ["TorchModuleToolTests", "assert_device", "tensors"]
