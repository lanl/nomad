from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from pydantic import BaseModel, ConfigDict, PrivateAttr

from nomad import fm_base_tool
from nomad.fm_base_tool import TorchModuleTool, default_device
from nomad.testing import TorchModuleToolTests, _test_devices, assert_device, tensors


class Input(BaseModel):
    value: int


class Output(BaseModel):
    value: int


class RecordingIdentity(torch.nn.Identity):
    def __init__(self):
        super().__init__()
        self.called = False

    def forward(self, input):
        self.called = True
        return input


class Adapter(TorchModuleTool[Input, Output, torch.Tensor, torch.Tensor]):
    args_schema: type[Input] = Input
    output_schema: type[Output] = Output
    description: str = "Add one"

    @classmethod
    def from_pretrained(cls, path):
        assert Path(path).joinpath("checkpoint").read_text() == "example"
        return cls(fm=RecordingIdentity())

    def preprocess(self, inputs):
        return torch.tensor([item.value for item in inputs], device=self.device)

    def _forward(self, values):
        return (self.fm(values) + 1).cpu()

    def postprocess(self, values):
        yield from [Output(value=int(value)) for value in values]


class AdapterExamples(TorchModuleToolTests):
    tool_class = Adapter

    @pytest.fixture
    def model_directory(self, tmp_path) -> Path:
        (tmp_path / "checkpoint").write_text("example")
        return tmp_path

    @pytest.fixture
    def inputs(self) -> list[Input]:
        return [Input(value=1), Input(value=3), Input(value=7)]


class TestWithExpectedOutputs(AdapterExamples):
    max_batch_size = 5

    @pytest.fixture
    def outputs(self) -> list[Output]:
        return [Output(value=2), Output(value=4), Output(value=8)]

    def test_loading_defaults_to_cpu(self, tool):
        assert fm_base_tool.default_device() == torch.device("cpu")
        assert default_device() == torch.device("cpu")
        assert tool.device == torch.device("cpu")

    def test_single_pair(self, obs):
        item, expected = obs
        assert expected.value == item.value + 1

    def test_batch_pairs(self, input_batched, obs_batched):
        items, expected = obs_batched
        assert len(items) in (1, 3, 5)
        assert len(items) == len(expected)
        assert items == input_batched
        assert all(
            out.value == inp.value + 1 for inp, out in zip(items, expected, strict=True)
        )
        if len(items) == 5:
            assert len({item.value for item in items}) < len(items)
            assert len({id(item) for item in items}) == len(items)


class TestWithoutExpectedOutputs(AdapterExamples):
    max_batch_size = 1

    def test_missing_references(self, obs, obs_batched):
        assert obs[1] is None
        assert obs_batched[1] == [None]


class TestForwardModes(AdapterExamples):
    forward_modes = ["real", "mock"]

    def fm_forward(self, forward, input):
        return input * 2

    @pytest.fixture
    def outputs(self, inputs, forward_mode):
        factor = 2 if forward_mode == "mock" else 1
        return [Output(value=item.value * factor + 1) for item in inputs]

    def test_custom_pipeline_and_call_inspection(
        self, tool, obs, mock_fm, forward_mode
    ):
        item, expected = obs
        self.assert_pipeline(tool, [item], [expected], mock_fm)
        assert mock_fm.call_args.args[0].tolist() == [item.value]
        assert tool.fm.called == (forward_mode == "real")

    def test_keyword_arguments_and_pytorch_hooks(self, tool, mock_fm, forward_mode):
        hook = Mock(return_value=None)
        handle = tool.fm.register_forward_hook(hook)
        values = torch.tensor([3.0])
        try:
            result = tool.fm(input=values)
        finally:
            handle.remove()
        factor = 2 if forward_mode == "mock" else 1
        torch.testing.assert_close(result, values * factor)
        mock_fm.assert_called_with(input=values)
        hook.assert_called()

    def test_per_test_mock_behavior(self, tool, mock_fm):
        mock_fm.assert_not_called()
        mock_fm.return_value = torch.tensor([10])
        assert tool(Input(value=1)).value == 11
        mock_fm.reset_mock()
        mock_fm.side_effect = lambda values: values + 5
        assert tool(Input(value=1)).value == 7
        mock_fm.assert_called()

    def test_other_model_instances_are_unaffected(self, tool, mock_fm):
        other = RecordingIdentity()
        values = torch.tensor([3])
        torch.testing.assert_close(other(values), values)
        mock_fm.assert_not_called()


class InvalidForwardModesExamples(AdapterExamples):
    """Collected only by the subprocess regression test below."""

    forward_modes = []

    @pytest.fixture
    def outputs(self, inputs, forward_mode):
        assert forward_mode in {"real", "mock"}
        return [Output(value=item.value + 1) for item in inputs]


@pytest.fixture
def adapter():
    return Adapter(fm=torch.nn.Identity(), device=torch.device("cpu"))


@pytest.fixture
def mock_fm(adapter, monkeypatch):
    mock = Mock(wraps=adapter.fm.forward)
    monkeypatch.setattr(adapter.fm, "forward", mock)
    return mock


def test_rejects_wrong_input_type(adapter, mock_fm):
    with pytest.raises(AssertionError, match="Input does not match args_schema"):
        TorchModuleToolTests().test_pipeline(adapter, (Output(value=1), None), mock_fm)


def test_rejects_wrong_output_type(adapter, monkeypatch, mock_fm):
    monkeypatch.setattr(Adapter, "postprocess", lambda self, values: [Input(value=2)])
    with pytest.raises(AssertionError, match="Output does not match output_schema"):
        TorchModuleToolTests().test_pipeline(adapter, (Input(value=1), None), mock_fm)


def test_rejects_missing_outputs(adapter, monkeypatch, mock_fm):
    monkeypatch.setattr(Adapter, "postprocess", lambda self, values: [])
    with pytest.raises(AssertionError, match="one output per input"):
        TorchModuleToolTests().test_pipeline(adapter, (Input(value=1), None), mock_fm)


def test_rejects_incorrect_prediction(adapter, mock_fm):
    with pytest.raises(AssertionError, match="Expected 40, got 4"):
        TorchModuleToolTests().test_pipeline(
            adapter, (Input(value=3), Output(value=40)), mock_fm
        )


def test_rejects_wrong_reference_type(adapter, mock_fm):
    with pytest.raises(AssertionError, match="Reference output does not match"):
        TorchModuleToolTests().test_pipeline(
            adapter, (Input(value=1), Input(value=2)), mock_fm
        )


def test_pipeline_rejects_bypassing_the_model(adapter, monkeypatch, mock_fm):
    monkeypatch.setattr(Adapter, "_forward", lambda self, values: values + 1)
    with pytest.raises(AssertionError, match="to have been called"):
        TorchModuleToolTests().assert_pipeline(
            adapter, [Input(value=1)], [Output(value=2)], mock_fm
        )


def test_pipeline_allows_multiple_model_calls(adapter, monkeypatch, mock_fm):
    def forward(self, values):
        return self.fm(self.fm(values)) + 1

    monkeypatch.setattr(Adapter, "_forward", forward)
    TorchModuleToolTests().assert_pipeline(
        adapter, [Input(value=1)], [Output(value=2)], mock_fm
    )


def test_pipeline_allows_deferred_model_calls(adapter, monkeypatch, mock_fm):
    def forward(self, values):
        yield from self.fm(values) + 1

    monkeypatch.setattr(Adapter, "_forward", forward)
    TorchModuleToolTests().assert_pipeline(
        adapter, [Input(value=1)], [Output(value=2)], mock_fm
    )


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_assert_pipeline_handles_meta_failures_automatically(adapter, mock_fm, device):
    adapter.device = torch.device(device)
    mock_fm.side_effect = RuntimeError("Tensor.item() cannot be called on meta tensors")
    expected = pytest.skip.Exception if device == "meta" else RuntimeError
    with pytest.raises(expected):
        TorchModuleToolTests().assert_pipeline(
            adapter, [Input(value=1)], [None], mock_fm
        )


def test_preprocess_checks_nested_tensors(adapter, monkeypatch):
    def preprocess(self, inputs):
        return {"nested": [SimpleNamespace(tensor=torch.empty(1, device="meta"))]}

    monkeypatch.setattr(Adapter, "preprocess", preprocess)
    with pytest.raises(AssertionError, match="expected tensor on cpu, got meta"):
        TorchModuleToolTests().test_preprocess_device(
            adapter, [Input(value=1)], torch.device("cpu")
        )


def test_preprocess_moves_parameters_and_buffers_to_fake_device(adapter):
    adapter.fm = torch.nn.Linear(1, 1)
    adapter.fm.register_buffer("offset", torch.tensor(1.0))
    TorchModuleToolTests().test_preprocess_device(
        adapter, [Input(value=1)], torch.device("meta")
    )
    assert adapter.device == torch.device("meta")
    assert adapter.fm.weight.device == torch.device("meta")
    assert adapter.fm.offset.device == torch.device("meta")


@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(lambda x: x[x > 0].sum().reshape(1), id="boolean-indexing"),
        pytest.param(lambda x: x[x.nonzero(as_tuple=True)], id="nonzero"),
        pytest.param(
            lambda x: torch.tensor([x.sum().item()], device=x.device), id="item"
        ),
        pytest.param(lambda x: x.cpu().to(x.device), id="cpu-copy"),
    ],
)
def test_unsupported_meta_preprocessing_is_skipped(
    adapter, monkeypatch, operation, mock_fm
):
    def preprocess(self, inputs):
        values = torch.tensor([item.value for item in inputs], device=self.device)
        return operation(values)

    monkeypatch.setattr(Adapter, "preprocess", preprocess)
    suite = TorchModuleToolTests()
    # These operations produce valid predictions on a real device.
    suite.test_pipeline(adapter, (Input(value=1), Output(value=2)), mock_fm)
    with pytest.raises(pytest.skip.Exception, match="Meta operation is unsupported"):
        suite.test_preprocess_device(adapter, [Input(value=1)], torch.device("meta"))


@pytest.mark.parametrize(
    ("device", "error"),
    [
        ("meta", NotImplementedError("preprocess is not implemented")),
        ("meta", RuntimeError("invalid model shape")),
        ("meta", ValueError("invalid input")),
        ("cpu", NotImplementedError("Cannot copy out of meta tensor; no data!")),
    ],
)
def test_unrelated_preprocessing_errors_are_not_skipped(
    adapter, monkeypatch, device, error
):
    def preprocess(self, inputs):
        raise error

    monkeypatch.setattr(Adapter, "preprocess", preprocess)
    with pytest.raises(type(error)) as caught:
        TorchModuleToolTests().test_preprocess_device(
            adapter, [Input(value=1)], torch.device(device)
        )
    assert caught.value is error


def test_custom_tests_can_skip_meta_failures():
    suite = TorchModuleToolTests()
    with suite.skip_meta_failures():
        assert torch.ones(1).item() == 1
    with pytest.raises(pytest.skip.Exception, match="Meta operation is unsupported"):
        with suite.skip_meta_failures():
            torch.ones(1, device="meta").item()


@pytest.mark.parametrize("device", [None, "meta", "cpu", "cuda"])
def test_skip_meta_failures_respects_the_selected_device(device):
    target = torch.device(device) if device is not None else None
    expected = pytest.skip.Exception if device in (None, "meta") else RuntimeError
    with pytest.raises(expected):
        with TorchModuleToolTests().skip_meta_failures(target):
            raise RuntimeError("Tensor.item() cannot be called on meta tensors")


def test_preprocess_allows_cpu_tensors(adapter, monkeypatch):
    def preprocess(self, inputs):
        return torch.tensor([item.value for item in inputs], device="cpu")

    monkeypatch.setattr(Adapter, "preprocess", preprocess)
    TorchModuleToolTests().test_preprocess_device(
        adapter, [Input(value=1)], torch.device("meta")
    )


def test_transfer_to_meta_checks_parameters_and_buffers(adapter):
    adapter.fm.register_parameter("weight", torch.nn.Parameter(torch.ones(1)))
    adapter.fm.register_buffer("offset", torch.ones(1))
    TorchModuleToolTests().test_fm_transfer(adapter, torch.device("meta"))
    assert adapter.device == torch.device("meta")
    assert adapter.fm.weight.device == torch.device("meta")
    assert adapter.fm.offset.device == torch.device("meta")


@pytest.mark.parametrize("target", ["cpu", "meta"])
def test_fm_transfer_checks_tensors_outside_the_model(target):
    class CachedAdapter(Adapter):
        cache: object

    adapter = CachedAdapter(
        fm=torch.nn.Identity(),
        device=torch.device("cpu"),
        cache=SimpleNamespace(tensor=torch.ones(1, device="meta")),
    )
    suite = TorchModuleToolTests()
    if target == "cpu":
        with pytest.raises(AssertionError, match=r"value.cache.tensor:.*got meta"):
            suite.test_fm_transfer(adapter, torch.device(target))
    else:
        suite.test_fm_transfer(adapter, torch.device(target))


def test_fm_transfer_allows_cpu_cache(adapter):
    adapter.fm.cache = {"tensor": torch.ones(1)}
    TorchModuleToolTests().test_fm_transfer(adapter, torch.device("meta"))
    assert adapter.fm.cache["tensor"].device == torch.device("cpu")


def test_inference_transfer_allows_cpu_tensors_on_meta_target(
    adapter, monkeypatch, mock_fm
):
    def preprocess(self, inputs):
        return torch.tensor([item.value for item in inputs], device="cpu")

    monkeypatch.setattr(Adapter, "preprocess", preprocess)
    TorchModuleToolTests().test_inference_transfer(
        adapter, ([Input(value=1)], [Output(value=2)]), torch.device("meta"), mock_fm
    )


def test_inference_transfer_skips_unsupported_meta_operations(adapter, mock_fm):
    with pytest.raises(pytest.skip.Exception, match="Meta operation is unsupported"):
        TorchModuleToolTests().test_inference_transfer(
            adapter,
            ([Input(value=1)], [Output(value=2)]),
            torch.device("meta"),
            mock_fm,
        )


def test_inference_transfer_rejects_wrong_device(adapter, monkeypatch, mock_fm):
    monkeypatch.setattr(
        Adapter, "preprocess", lambda self, inputs: torch.ones(1, device="meta")
    )
    with pytest.raises(AssertionError, match="expected tensor on cpu, got meta"):
        TorchModuleToolTests().test_inference_transfer(
            adapter, ([Input(value=1)], [Output(value=2)]), torch.device("cpu"), mock_fm
        )


@pytest.mark.parametrize(
    ("accelerator", "count", "expected"),
    [
        (None, 0, ["cpu", "meta"]),
        ("cuda", 1, ["cpu", "meta", "cuda:0"]),
        ("cuda", 4, ["cpu", "meta", "cuda:0", "cuda:1"]),
    ],
)
def test_device_selection_limits_accelerators(
    monkeypatch, accelerator, count, expected
):
    monkeypatch.setattr(
        torch.accelerator,
        "current_accelerator",
        lambda check_available: torch.device(accelerator) if accelerator else None,
    )
    monkeypatch.setattr(torch.accelerator, "device_count", lambda: count)
    assert _test_devices() == [torch.device(name) for name in expected]


def test_pipeline_rejects_forward_tensors_on_wrong_device(
    adapter, monkeypatch, mock_fm
):
    monkeypatch.setattr(
        Adapter,
        "_forward",
        lambda self, values: self.fm(values).to("meta"),
    )
    with pytest.raises(AssertionError, match="expected tensor on cpu, got meta"):
        TorchModuleToolTests().test_pipeline(adapter, (Input(value=1), None), mock_fm)


def test_pipeline_rejects_postprocess_tensors_on_wrong_device(
    adapter, monkeypatch, mock_fm
):
    class TensorOutput(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True)
        value: torch.Tensor

    adapter.output_schema = TensorOutput
    monkeypatch.setattr(
        Adapter,
        "postprocess",
        lambda self, values: [TensorOutput(value=torch.empty(1, device="meta"))],
    )
    with pytest.raises(AssertionError, match="expected tensor on cpu, got meta"):
        TorchModuleToolTests().test_pipeline(adapter, (Input(value=1), None), mock_fm)


@pytest.mark.parametrize("reuse_tool", [True, False])
def test_repeated_loading_rejects_shared_state(
    adapter, tmp_path, monkeypatch, reuse_tool
):
    other = adapter if reuse_tool else Adapter(fm=adapter.fm, device=adapter.device)
    monkeypatch.setattr(Adapter, "from_pretrained", lambda path: other)
    suite = AdapterExamples()
    message = "fresh tool" if reuse_tool else "independent model"
    with pytest.raises(AssertionError, match=message):
        suite.test_from_pretrained_multiple_times(adapter, tmp_path)


@pytest.mark.parametrize(
    ("maximum", "sizes"),
    [
        (0, [1]),
        (True, [1]),
        (2.0, [1]),
        (5, [0]),
        (5, [6]),
        (5, [1.1]),
        (5, [float("nan")]),
        (5, [True]),
        (5, []),
        (5, None),
        (5, "1"),
    ],
)
def test_invalid_batch_configuration(tmp_path, maximum, sizes):
    suite = AdapterExamples()
    suite.max_batch_size = maximum
    suite.batch_sizes = sizes
    with pytest.raises(AssertionError):
        suite.test_configuration(tmp_path, [Input(value=1)], None)


@pytest.mark.parametrize("modes", [[], None, "real", ["invalid"], [True], [[]]])
def test_invalid_forward_modes(tmp_path, modes):
    suite = AdapterExamples()
    suite.forward_modes = modes
    with pytest.raises(AssertionError, match="forward_modes"):
        suite.test_configuration(tmp_path, [Input(value=1)], None)


def test_invalid_forward_modes_are_not_hidden_by_reference_fixtures():
    node = (
        f"{Path(__file__).resolve()}::InvalidForwardModesExamples::test_configuration"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            node,
            "-o",
            "python_classes=InvalidForwardModesExamples",
            "-p",
            "no:cacheprovider",
            "-q",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == pytest.ExitCode.TESTS_FAILED, (
        result.stdout + result.stderr
    )
    assert "forward_modes must be a nonempty list" in result.stdout
    assert "1 failed" in result.stdout


@pytest.mark.parametrize("method", [None, "", 3])
def test_invalid_forward_method_name(tmp_path, method):
    suite = AdapterExamples()
    suite.fm_forward_method = method
    with pytest.raises(AssertionError, match="fm_forward_method"):
        suite.test_configuration(tmp_path, [Input(value=1)], None)


def test_invalid_forward_hook(tmp_path):
    suite = AdapterExamples()
    suite.fm_forward = None
    with pytest.raises(AssertionError, match="fm_forward must be callable"):
        suite.test_configuration(tmp_path, [Input(value=1)], None)


@pytest.mark.parametrize(
    ("inputs", "outputs", "message"),
    [
        ([], None, "inputs must be a nonempty list"),
        ([1], None, "inputs must contain Pydantic models"),
        ((Input(value=1),), None, "inputs must be a nonempty list"),
        ([Input(value=1)] * 3, [], "one entry per input"),
        ([Input(value=1)] * 3, [1, 2, 3], "outputs must contain Pydantic models"),
        ([Input(value=1)] * 3, (), "outputs must be a list or None"),
    ],
)
def test_invalid_example_configuration(tmp_path, inputs, outputs, message):
    with pytest.raises(AssertionError, match=message):
        AdapterExamples().test_configuration(tmp_path, inputs, outputs)


def test_invalid_tool_class(tmp_path):
    suite = AdapterExamples()
    suite.tool_class = torch.nn.Identity
    with pytest.raises(
        AssertionError, match="tool_class must be a TorchModuleTool subclass"
    ):
        suite.test_configuration(tmp_path, [Input(value=1)] * 3, None)


def test_model_directory_must_exist(tmp_path):
    with pytest.raises(AssertionError, match="Model directory does not exist"):
        AdapterExamples().test_configuration(
            tmp_path / "missing", [Input(value=1)] * 3, None
        )


def test_configuration_reports_multiple_problems_together(tmp_path):
    suite = AdapterExamples()
    suite.max_batch_size = 0
    with pytest.raises(AssertionError) as error:
        suite.test_configuration(tmp_path / "missing", [], [Output(value=1)])
    message = str(error.value)
    assert "max_batch_size must be a positive integer" in message
    assert "Model directory does not exist" in message
    assert "inputs must be a nonempty list" in message
    assert "outputs must have one entry per input" in message


def test_batch_size_rounding_and_deduplication():
    suite = TorchModuleToolTests()
    assert suite._batch_sizes() == [1, 2]
    suite.max_batch_size = 5
    suite.batch_sizes = [1, 2, 0.5, 1.0]
    assert suite._batch_sizes() == [1, 2, 3, 5]


def test_inputs_must_be_collection_safe():
    class RuntimeExamples(TorchModuleToolTests):
        @pytest.fixture
        def inputs(self, tmp_path):
            return [Input(value=1)]

    with pytest.raises(pytest.UsageError, match="taking only self"):
        RuntimeExamples()._input_count()


def test_empty_inputs_are_rejected():
    class EmptyExamples(TorchModuleToolTests):
        @pytest.fixture
        def inputs(self):
            return []

    with pytest.raises(pytest.UsageError, match="inputs must return a nonempty list"):
        EmptyExamples()._input_count()


def test_walks_cyclic_objects_slots_and_pydantic_state():
    @dataclass(slots=True)
    class Slotted:
        value: object

    class PrivateSlot:
        __slots__ = ("__value",)

        def __init__(self, value):
            self.__value = value

        @property
        def forbidden(self):
            raise AssertionError("Properties must not be evaluated")

    class Schema(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
        value: torch.Tensor
        _private: object = PrivateAttr()

    expected_tensors = [torch.tensor([i]) for i in range(6)]
    schema = Schema(value=expected_tensors[0], extra=expected_tensors[1])
    schema._private = expected_tensors[2]
    graph = SimpleNamespace(
        schema=schema,
        slot=Slotted(PrivateSlot(expected_tensors[3])),
        mapping={expected_tensors[4]: {expected_tensors[5]}},
    )
    graph.cycle = graph
    graph.again = expected_tensors[0]
    found = list(tensors(graph))
    assert {id(tensor) for _, tensor in found} == {id(t) for t in expected_tensors}
    assert all(path.startswith("value.") for path, _ in found)
    assert_device(graph, [torch.device("cpu")])


def test_assert_device_accepts_multiple_allowed_devices():
    value = {
        "cpu": torch.ones(1),
        "nested": SimpleNamespace(tensor=torch.ones(1, device="meta")),
    }
    assert_device(value, [torch.device("meta"), torch.device("cpu")])


def test_assert_device_requires_explicit_cpu_permission():
    with pytest.raises(AssertionError, match=r"value\['tensor'\]:.*got cpu"):
        assert_device({"tensor": torch.ones(1)}, [torch.device("meta")])


def test_assert_device_normalizes_devices():
    assert_device(torch.ones(1), [torch.device("cpu:0")])


@pytest.mark.parametrize(
    "device",
    [device for device in _test_devices() if device.type not in {"cpu", "meta"}],
    ids=str,
)
def test_reference_comparison_allows_cpu_reference_for_accelerator_result(device):
    class TensorOutput(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True)
        value: torch.Tensor

    TorchModuleToolTests().assert_output_equal(
        TensorOutput(value=torch.ones(2, device=device)),
        TensorOutput(value=torch.ones(2)),
    )


def test_reference_comparison_supports_tensor_fields():
    class TensorOutput(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True)
        tensor: torch.Tensor
        score: float

    suite = TorchModuleToolTests()
    expected = TensorOutput(tensor=torch.tensor([1.0, 2.0]), score=1.0)
    suite.assert_output_equal(
        TensorOutput(tensor=torch.tensor([1.0, 2.000001]), score=1.0000001), expected
    )
    with pytest.raises(AssertionError):
        suite.assert_output_equal(
            TensorOutput(tensor=torch.tensor([1.0, 3.0]), score=1.0), expected
        )
