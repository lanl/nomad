from __future__ import annotations

import inspect
import json
import math
import random
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, Literal, get_args
from unittest.mock import Mock, patch

import pytest
import torch
from pydantic import BaseModel

from nomad._torch_module_compat import is_torch_module_tool_instance

from . import fm_base_tool
from .fm_base_tool import TorchModuleTool

_MetaErrorAction = Literal["skip", "ignore", "error"]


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


def assert_pipeline[Input: BaseModel, Output: BaseModel](
    tool: TorchModuleTool[Input, Output, Any, Any],
    inputs: list[Input],
    expected: list[Output] | None = None,
    assert_output: Callable[[Input, Output, Output | None], None] | None = None,
) -> None:
    """Check schemas, devices, and output count as the adapter yields predictions.

    If supplied, ``expected`` must have one reference per input. To check prediction
    values, pass an ``assert_output(input, output, reference)`` callback. It runs
    once per prediction and receives ``None`` when the reference is absent.
    """
    allowed_devices = [tool.device, torch.device("cpu")]
    assert issubclass(tool.args_schema, BaseModel)
    assert issubclass(tool.output_schema, BaseModel)
    if expected is not None:
        assert len(expected) == len(inputs), "expected must have one entry per input"
    for item in inputs:
        assert isinstance(item, tool.args_schema), "Input does not match args_schema"
    # Check intermediate tensors during the adapter's own batch execution.
    forward = tool._forward

    def checked_forward(model_inputs):
        assert_device(model_inputs, allowed_devices)
        model_output = forward(model_inputs)
        assert_device(model_output, allowed_devices)
        return model_output

    count = 0
    with patch.object(tool, "_forward", checked_forward), torch.inference_mode():
        for result in tool.batch_as_completed(inputs, max_concurency=len(inputs)):
            assert count < len(inputs), "postprocess must return one output per input"
            assert isinstance(result, tool.output_schema), (
                "Output does not match output_schema"
            )
            assert_device(result, allowed_devices)
            reference = None
            if expected is not None:
                reference = expected[count]
                assert isinstance(reference, tool.output_schema), (
                    "Reference output does not match output_schema"
                )
            if assert_output is not None:
                assert_output(inputs[count], result, reference)
            count += 1
    assert count == len(inputs), "postprocess must return one output per input"


def _test_devices() -> list[torch.device]:
    devices = [torch.device("cpu"), torch.device("meta")]
    accelerator = torch.accelerator.current_accelerator(check_available=True)
    if accelerator is not None:
        devices.extend(
            torch.device(accelerator.type, index)
            for index in range(min(2, torch.accelerator.device_count()))
        )
    return devices


def _split_queries[Input: BaseModel, Output: BaseModel](
    queries: list[Input] | tuple[list[Input], list[Output]],
) -> tuple[list[Input], list[Output] | None]:
    if isinstance(queries, tuple):
        if len(queries) != 2:
            raise pytest.UsageError(
                "queries must return an input list or an (inputs, outputs) tuple"
            )
        inputs, outputs = queries
        if not isinstance(outputs, list):
            raise pytest.UsageError("query outputs must be a list")
    else:
        inputs, outputs = queries, None

    errors = []
    if not isinstance(inputs, list) or not inputs:
        errors.append("query inputs must be a nonempty list")
    elif not all(isinstance(item, BaseModel) for item in inputs):
        errors.append("query inputs must contain Pydantic models")
    if outputs is not None:
        if isinstance(inputs, list) and len(inputs) != len(outputs):
            errors.append("query outputs must have one entry per input")
        if not all(isinstance(item, BaseModel) for item in outputs):
            errors.append("query outputs must contain Pydantic models")
    if errors:
        raise pytest.UsageError("\n- ".join(errors))

    return inputs, outputs


class TorchModuleToolTests[Input: BaseModel, Output: BaseModel](ABC):
    """Reusable pytest checks for :class:`~nomad.fm_base_tool.TorchModuleTool`.

    In a ``Test``-prefixed subclass, set :attr:`tool_class` and define the
    :meth:`model_directory` and :meth:`queries` fixtures. The inherited tests check
    model loading, schemas, single and batched predictions, and device placement.

    See :doc:`/guides/testing` for examples.
    """

    tool_class: ClassVar[type[TorchModuleTool]]
    """Adapter class to load and test."""

    max_batch_size: ClassVar[int] = 2
    """Maximum number of examples in a test batch."""

    batch_sizes: ClassVar[list[int | float]] = [1, 0.5, 1.0]
    """Integer batch sizes or fractions of :attr:`max_batch_size` (rounded up)."""

    fm_forward_method: ClassVar[str] = "forward"
    """Name of the method on ``tool.fm`` that :meth:`mock_fm` wraps."""

    default_meta_error_action: ClassVar[_MetaErrorAction] = "skip"
    """Default action for unsupported meta operations in :meth:`handle_meta_errors`."""

    @pytest.fixture
    @abstractmethod
    def model_directory(self) -> Path:
        """Return the model directory for :attr:`tool_class`.

        The :meth:`tool` fixture passes this path to
        :meth:`~nomad.fm_base_tool.TorchModuleTool.from_pretrained`.

        .. tip::

            Use :class:`~nomad.hub.RepoSpec` to fetch a published checkpoint.
            See :ref:`test-a-published-model` for an example.
        """

    @pytest.fixture
    @abstractmethod
    def queries(self) -> list[Input] | tuple[list[Input], list[Output]]:
        """Return a nonempty input list or an ``(inputs, expected_outputs)`` tuple.

        When supplying references, return one per input in the same order.

        .. warning::

            Pytest calls this fixture during collection. Accept only ``self``
            and return examples in a stable order. Keep checkpoint setup in
            :meth:`model_directory`.
        """

    def _collect_observations(self) -> tuple[list[Input], list[Output] | None]:
        function = inspect.unwrap(type(self).queries)
        if list(inspect.signature(function).parameters) != ["self"]:
            raise pytest.UsageError(
                "queries must be a simple fixture method taking only self; "
                "pytest needs its examples during collection"
            )
        return _split_queries(function(self))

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

    def pytest_generate_tests(self, metafunc: pytest.Metafunc) -> None:
        """Parameterize observations, batch sizes, and transfer devices.

        Generate one :meth:`obs` case per input, one batch case per distinct
        resolved size, and CPU, meta, and up to two accelerator cases for
        :meth:`device`. Invalid example counts or batch sizes produce a
        skipped placeholder so :meth:`test_configuration` can report the error.
        """
        if "obs" in metafunc.fixturenames:
            try:
                inputs, _ = self._collect_observations()
                parameters = [
                    pytest.param(index, id=f"obs-{index}")
                    for index in range(len(inputs))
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
        """Run each device test on CPU, on the meta device, and on up to two available accelerators.

        Use :meth:`handle_meta_errors` for operations that PyTorch's
        :external+torch:doc:`meta device <meta>` does not support.
        """
        assert isinstance(request.param, torch.device), "device must be a torch.device"
        return request.param

    @pytest.fixture
    def _observations(self, queries, tool):
        inputs, outputs = _split_queries(queries)
        for item in inputs:
            assert isinstance(item, tool.args_schema), (
                "Input does not match args_schema"
            )
        if outputs is not None:
            for expected in outputs:
                assert isinstance(expected, tool.output_schema), (
                    "Reference does not match output_schema"
                )
        return inputs, outputs

    @pytest.fixture
    def obs(self, request, _observations, tool) -> tuple[Input, Output | None]:
        """Return a copied ``(input, expected_output)`` pair for one example from :meth:`queries`.

        ``expected_output`` is ``None`` when the :meth:`queries` fixture returns only inputs.
        """
        inputs, outputs = _observations
        index = request.param
        expected = outputs[index] if outputs is not None else None
        item, expected = deepcopy((inputs[index], expected))
        assert isinstance(item, tool.args_schema), "Input does not match args_schema"
        if outputs is not None:
            assert isinstance(expected, tool.output_schema), (
                "Reference does not match output_schema"
            )
        return item, expected

    @pytest.fixture
    def input(self, obs, tool) -> Input:
        """Return a single input defined by :meth:`queries` for the current test case."""
        item, _ = obs
        assert isinstance(item, tool.args_schema), "Input does not match args_schema"
        return item

    @pytest.fixture
    def _batch_indices(self, request, _observations):
        inputs, _ = _observations
        size = request.param
        indices = random.Random(size).choices(range(len(inputs)), k=size)
        assert len(indices) == size > 0, "Expected one index for each batch item"
        assert all(type(i) is int and 0 <= i < len(inputs) for i in indices), (
            "Batch indices must be valid input indices"
        )
        return indices

    @pytest.fixture
    def obs_batched(
        self, _observations, _batch_indices, tool
    ) -> tuple[list[Input], list[Output] | None]:
        """Return ``(inputs, expected_outputs)`` for each batch size.

        Sample randomly with replacement to fill each size in :attr:`batch_sizes`,
        using a fixed seed for reproducibility. Observations are deep copied, so
        mutating one does not affect another.

        ``expected_outputs`` is ``None`` when :meth:`queries` returns only inputs.
        """
        inputs, outputs = _observations
        if outputs is None:
            batch_inputs = [deepcopy(inputs[i]) for i in _batch_indices]
            batch_outputs = None
        else:
            pairs = [deepcopy((inputs[i], outputs[i])) for i in _batch_indices]
            batch_inputs = [pair[0] for pair in pairs]
            batch_outputs = [pair[1] for pair in pairs]
            for expected in batch_outputs:
                assert isinstance(expected, tool.output_schema), (
                    "Reference does not match output_schema"
                )
        assert batch_inputs, "Expected a nonempty input batch"
        for item in batch_inputs:
            assert isinstance(item, tool.args_schema), (
                "Input does not match args_schema"
            )
        return batch_inputs, batch_outputs

    @pytest.fixture
    def input_batched(self, obs_batched, tool) -> list[Input]:
        """Return the input list from :meth:`obs_batched` for each batch size."""
        inputs, _ = obs_batched
        assert isinstance(inputs, list) and inputs, "Expected a nonempty list of inputs"
        for item in inputs:
            assert isinstance(item, tool.args_schema), (
                "Input does not match args_schema"
            )
        return inputs

    @pytest.fixture
    def tool(self, capfd, model_directory: Path) -> TorchModuleTool:
        """Load a fresh adapter with ``tool_class.from_pretrained(str(model_directory))``.

        No additional keyword arguments are supplied. Loading must leave stdout empty.
        Each test case receives an independent instance, allowing device tests to
        move its model to meta.
        """
        assert isinstance(model_directory, Path), "model_directory must return a Path"
        assert model_directory.is_dir(), (
            f"Model directory does not exist: {model_directory}"
        )
        assert issubclass(self.tool_class, TorchModuleTool)
        tool = self.tool_class.from_pretrained(str(model_directory))
        assert is_torch_module_tool_instance(tool)
        assert isinstance(tool, self.tool_class), (
            f"from_pretrained must return an instance of {self.tool_class.__name__}"
        )
        stdout = capfd.readouterr().out
        assert not stdout, f"Adapter must not write to stdout: {stdout}"
        return tool

    def fm_forward(self, forward: Callable[..., Any], *args, **kwargs) -> Any:
        """Mock the forward pass of the adapter's foundation model.

        Override this ordinary method to fake model outputs. ``forward`` is the
        original bound method, so you can call it without recursing into the mock.
        Remaining arguments are exactly those the adapter passes to the model::

            def fm_forward(self, forward, x):
                return x.new_zeros((len(x), 1))

        Match your model's return structure, batch shape, and device.

        .. tip::

            Mocking computation still loads the model through :meth:`tool`. To avoid
            loading expensive weights, supply a lightweight model through its loader.
        """
        return forward(*args, **kwargs)

    @pytest.fixture
    def mock_fm(self, tool, monkeypatch) -> Mock:
        """Return the mocked forward method for this test's ``tool.fm``.

        Patch :attr:`fm_forward_method` on this test's model instance, retaining
        parameters, buffers, device transfers, and PyTorch call hooks. Calls go
        through :meth:`fm_forward`, which invokes the original method by default.

        Custom tests may inspect ``call_args``, use :class:`~unittest.mock.Mock`
        assertions, or set ``return_value`` or ``side_effect`` for a specific
        case. The fixture restores the original method after the test::

            def test_score(self, tool, input, mock_fm):
                mock_fm.return_value = torch.tensor([[0.25]])
                assert tool(input).score == 0.25
                mock_fm.assert_called()
        """
        forward = getattr(tool.fm, self.fm_forward_method, None)
        assert callable(forward), (
            f"fm_forward_method must name a callable on tool.fm: "
            f"{self.fm_forward_method!r}"
        )
        mock = Mock(
            name=f"fm.{self.fm_forward_method}", wraps=partial(self.fm_forward, forward)
        )
        monkeypatch.setattr(tool.fm, self.fm_forward_method, mock)
        assert getattr(tool.fm, self.fm_forward_method) is mock, (
            f"mock_fm must replace tool.fm.{self.fm_forward_method}"
        )
        return mock

    def assert_output(
        self, input: Input, output: Output, expected_output: Output | None = None
    ) -> None:
        """Override to add checks for a single prediction. The default does nothing."""
        pass

    @contextmanager
    def handle_meta_errors(
        self,
        device: torch.device | None = None,
        *,
        action: _MetaErrorAction | None = None,
    ) -> Iterator[None]:
        """Handle recognized errors from unsupported meta operations.

        With ``"skip"``, skip the test. With ``"ignore"``, suppress the exception
        and continue after the context block. With ``"error"``, re-raise it.
        Passing ``None`` uses :attr:`default_meta_error_action` (initially ``"skip"``).

        Pass the target device to limit error handling to tests running on the
        meta device.

        Usage::

            with self.handle_meta_errors(device):
                model_inputs = tool.preprocess(input_batched)
        """
        if action is None:
            action = self.default_meta_error_action
        if action not in get_args(_MetaErrorAction):
            raise ValueError(f"Unknown meta error action: {action!r}")
        try:
            yield
        except RuntimeError as error:
            if action == "error" or (device is not None and device.type != "meta"):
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
            if not (
                unsupported_meta
                or message == "tensor.item() cannot be called on meta tensors"
            ):
                raise
            if action == "skip":
                pytest.skip(f"Meta operation is unsupported: {error}")

    def test_from_pretrained(self, tool):
        """Check that loading returns a ``TorchModuleTool`` of :attr:`tool_class`."""
        assert is_torch_module_tool_instance(tool)
        assert isinstance(tool, TorchModuleTool)
        assert isinstance(tool, self.tool_class)

    def test_no_stdout(self, capfd, tool, input_batched, device, mock_fm):
        """Check that an adapter does not write to stdout in operation"""
        with self.handle_meta_errors(device, action="ignore"):
            tool.fm = tool.fm.to(device)
            tool.device = device
            tool.batch(input_batched, max_concurency=len(input_batched))
            mock_fm.assert_called()
        stdout = capfd.readouterr().out
        assert not stdout, f"Adapter must not write to stdout: {stdout}"

    def test_json_schemas(self, tool):
        """Check that `args_schema` and `output_schema` for the tool can be published as JSON"""
        json.dumps(tool.args_schema.model_json_schema())
        json.dumps(tool.output_schema.model_json_schema())

    def test_configuration(self, model_directory):
        """Report configuration problems together without loading the adapter.

        Validate the tool subclass, existing model directory, nonempty input
        list, Pydantic example types, optional output pairing, ``queries`` fixture
        signature, batch settings, and forward hook. Pipeline tests subsequently
        check the adapter's specific schema types and model method availability.
        """
        errors = []
        tool_class = getattr(self, "tool_class", None)
        if not isinstance(tool_class, type) or not issubclass(
            tool_class, TorchModuleTool
        ):
            errors.append("tool_class must be a TorchModuleTool subclass")
        for validate in (self._batch_sizes, self._collect_observations):
            try:
                validate()
            except pytest.UsageError as error:
                errors.append(str(error))
        if not isinstance(self.fm_forward_method, str) or not self.fm_forward_method:
            errors.append("fm_forward_method must be a nonempty method name")
        if not callable(self.fm_forward):
            errors.append("fm_forward must be callable")
        if self.default_meta_error_action not in get_args(_MetaErrorAction):
            errors.append(
                'default_meta_error_action must be "skip", "ignore", or "error"'
            )
        if not isinstance(model_directory, Path):
            errors.append("model_directory must return a Path")
        elif not model_directory.is_dir():
            errors.append(f"Model directory does not exist: {model_directory}")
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
        preprocessing operations follow :meth:`handle_meta_errors`.
        """
        tool.fm = tool.fm.to(device)
        tool.device = device
        allowed_devices = [device, torch.device("cpu")]
        assert_device(tool, allowed_devices)
        with torch.inference_mode(), self.handle_meta_errors(device):
            model_inputs = tool.preprocess(input_batched)
            assert_device(model_inputs, allowed_devices)

    def test_pipeline(self, tool, obs, mock_fm):
        """Check the pipeline, schema types, and device placement for each input."""
        item, expected = obs
        with self.handle_meta_errors(tool.device):
            assert_pipeline(
                tool,
                [item],
                [expected] if expected is not None else None,
                self.assert_output,
            )
            mock_fm.assert_called()

    def test_pipeline_batched(self, tool, obs_batched, mock_fm):
        """Check the pipeline and paired results for each configured batch size."""
        inputs, expected = obs_batched
        with self.handle_meta_errors(tool.device):
            assert_pipeline(tool, inputs, expected, self.assert_output)
            mock_fm.assert_called()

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

        Run ``preprocess`` → ``_forward`` → ``postprocess`` and check schema types
        and result counts. Tensors in model inputs,
        intermediate outputs, and final results may be on ``tool.device`` or CPU.
        Recognized meta limitations follow :attr:`default_meta_error_action`.
        """
        tool.fm = tool.fm.to(device)
        tool.device = device
        inputs, expected = obs_batched
        with self.handle_meta_errors(device):
            assert_pipeline(tool, inputs, expected, self.assert_output)
            mock_fm.assert_called()


__all__ = ["TorchModuleToolTests", "assert_device", "assert_pipeline", "tensors"]
