from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
from pydantic import BaseModel, ConfigDict, PrivateAttr, PydanticInvalidForJsonSchema

from nomad import fm_base_tool
from nomad.fm_base_tool import TorchModuleTool, default_device
from nomad.testing import (
    TorchModuleToolTests,
    _test_devices,
    assert_device,
    assert_pipeline,
    tensors,
)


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
    def queries(self) -> list[Input]:
        return [Input(value=1), Input(value=3), Input(value=7)]


def test_required_fixtures_are_abstract():
    assert TorchModuleToolTests.__abstractmethods__ == {"model_directory", "queries"}
    with pytest.raises(TypeError, match="model_directory.*queries"):
        TorchModuleToolTests()


class TestWithExpectedOutputs(AdapterExamples):
    max_batch_size = 5

    @pytest.fixture
    def queries(self) -> tuple[list[Input], list[Output]]:
        return (
            [Input(value=1), Input(value=3), Input(value=7)],
            [Output(value=2), Output(value=4), Output(value=8)],
        )

    def test_loading_defaults_to_cpu(self, tool):
        assert fm_base_tool.default_device() == torch.device("cpu")
        assert default_device() == torch.device("cpu")
        assert tool.device == torch.device("cpu")

    def test_tool_fixture_rejects_loader_stdout(self, monkeypatch, request):
        load = self.tool_class.from_pretrained

        def noisy_load(path):
            os.write(1, b"Loading checkpoint\n")
            return load(path)

        monkeypatch.setattr(self.tool_class, "from_pretrained", noisy_load)
        with pytest.raises(
            AssertionError, match="Adapter must not write to stdout: Loading checkpoint"
        ):
            request.getfixturevalue("tool")

    def test_tool_fixture_rejects_a_different_adapter(self, monkeypatch, request):
        class OtherAdapter(Adapter):
            pass

        monkeypatch.setattr(self, "tool_class", OtherAdapter)
        monkeypatch.setattr(OtherAdapter, "from_pretrained", Adapter.from_pretrained)
        with pytest.raises(
            AssertionError, match="must return an instance of OtherAdapter"
        ):
            request.getfixturevalue("tool")

    @pytest.mark.parametrize("schema", ["args_schema", "output_schema"])
    def test_observations_use_loaded_schema(self, tool, schema, request):
        class CheckpointSchema(getattr(tool, schema)):
            pass

        setattr(tool, schema, CheckpointSchema)
        with pytest.raises(AssertionError, match=schema):
            request.getfixturevalue("_observations")

    def test_mock_records_original_forward(self, tool, mock_fm):
        values = torch.tensor([3])
        torch.testing.assert_close(tool.fm(input=values), values)
        mock_fm.assert_called_once_with(input=values)
        assert tool.fm.called

    def test_single_pair(self, obs, input):
        item, expected = obs
        assert input is item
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
    max_batch_size = 3

    def test_single_input(self, input):
        assert isinstance(input, Input)

    def test_missing_references(self, obs, obs_batched):
        assert obs[1] is None
        assert obs_batched[1] is None


class TestCustomForward(AdapterExamples):
    def fm_forward(self, forward, input):
        return input * 2

    @pytest.fixture
    def queries(self) -> tuple[list[Input], list[Output]]:
        inputs = [Input(value=1), Input(value=3), Input(value=7)]
        return inputs, [Output(value=item.value * 2 + 1) for item in inputs]

    def test_custom_pipeline_and_call_inspection(self, tool, obs, mock_fm):
        item, expected = obs
        assert_pipeline(tool, [item], [expected], self.assert_output)
        assert mock_fm.call_args.args[0].tolist() == [item.value]
        assert not tool.fm.called

    def test_keyword_arguments_and_pytorch_hooks(self, tool, mock_fm):
        hook = Mock(return_value=None)
        handle = tool.fm.register_forward_hook(hook)
        values = torch.tensor([3.0])
        try:
            result = tool.fm(input=values)
        finally:
            handle.remove()
        torch.testing.assert_close(result, values * 2)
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


@pytest.fixture
def adapter():
    return Adapter(fm=torch.nn.Identity(), device=torch.device("cpu"))


@pytest.fixture
def mock_fm(adapter, monkeypatch):
    mock = Mock(wraps=adapter.fm.forward)
    monkeypatch.setattr(adapter.fm, "forward", mock)
    return mock


def test_no_stdout_keeps_earlier_output(capfd, adapter, mock_fm):
    print("Preparing the checkpoint")
    with pytest.raises(
        AssertionError,
        match="Adapter must not write to stdout: Preparing the checkpoint",
    ):
        AdapterExamples().test_no_stdout(
            capfd, adapter, [Input(value=1)], torch.device("cpu"), mock_fm
        )


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("fd", [1, 2])
def test_adapter_stdout(capfd, adapter, mock_fm, device, fd):
    def with_banner(values):
        assert values.device == torch.device(device)
        assert len(values) == 2
        os.write(fd, b"Model startup banner\n")
        return values

    mock_fm.side_effect = with_banner
    suite = AdapterExamples()
    suite.default_meta_error_action = "error"
    inputs = [Input(value=1), Input(value=2)]
    expected = (
        pytest.raises(
            AssertionError,
            match="Adapter must not write to stdout: Model startup banner",
        )
        if fd == 1
        else nullcontext()
    )
    with expected:
        suite.test_no_stdout(capfd, adapter, inputs, torch.device(device), mock_fm)


@pytest.mark.parametrize("schema_attr", ["args_schema", "output_schema"])
def test_rejects_unpublishable_schema(adapter, schema_attr):
    class RawTensorSchema(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True)
        value: torch.Tensor

    setattr(adapter, schema_attr, RawTensorSchema)
    with pytest.raises(PydanticInvalidForJsonSchema):
        AdapterExamples().test_json_schemas(adapter)


def test_rejects_wrong_input_type(adapter, mock_fm):
    with pytest.raises(AssertionError, match="Input does not match args_schema"):
        AdapterExamples().test_pipeline(adapter, (Output(value=1), None), mock_fm)


def test_rejects_wrong_output_type(adapter, monkeypatch, mock_fm):
    monkeypatch.setattr(Adapter, "postprocess", lambda self, values: [Input(value=2)])
    with pytest.raises(AssertionError, match="Output does not match output_schema"):
        AdapterExamples().test_pipeline(adapter, (Input(value=1), None), mock_fm)


def test_rejects_missing_outputs(adapter, monkeypatch, mock_fm):
    monkeypatch.setattr(Adapter, "postprocess", lambda self, values: [])
    with pytest.raises(AssertionError, match="one output per input"):
        AdapterExamples().test_pipeline(adapter, (Input(value=1), None), mock_fm)


def test_default_accepts_different_reference_value(adapter, mock_fm):
    AdapterExamples().test_pipeline(
        adapter, (Input(value=3), Output(value=40)), mock_fm
    )


@pytest.mark.parametrize("references", [None, [Output(value=4), Output(value=2)]])
def test_assert_output_receives_each_input_and_optional_reference(adapter, references):
    check = Mock()
    inputs = [Input(value=3), Input(value=1)]
    assert assert_pipeline(adapter, inputs, references, assert_output=check) is None
    assert check.call_args_list == [
        call(inputs[0], Output(value=4), references[0] if references else None),
        call(inputs[1], Output(value=2), references[1] if references else None),
    ]


def test_standalone_pipeline_without_references_or_callback(adapter):
    assert_pipeline(adapter, [Input(value=1)])


def test_assert_pipeline_checks_each_prediction_as_it_is_yielded(adapter, monkeypatch):
    inputs = [Input(value=1), Input(value=3)]
    predictions = [Output(value=2), Output(value=4)]
    check = Mock()

    def stream(inputs, **kwargs):
        yield predictions[0]
        check.assert_called_once_with(inputs[0], predictions[0], None)
        yield predictions[1]

    stream_batch = Mock(side_effect=stream)
    monkeypatch.setattr(Adapter, "batch_as_completed", stream_batch)
    assert_pipeline(adapter, inputs, assert_output=check)
    stream_batch.assert_called_once()
    assert check.call_args_list[-1] == call(inputs[1], predictions[1], None)


def test_assert_pipeline_rejects_extra_predictions(adapter, monkeypatch):
    monkeypatch.setattr(
        Adapter, "postprocess", lambda self, values: [Output(value=2)] * 2
    )
    with pytest.raises(AssertionError, match="one output per input"):
        assert_pipeline(adapter, [Input(value=1)])
    assert "_forward" not in vars(adapter)


@pytest.mark.parametrize("references", [None, [Output(value=4), Output(value=2)]])
def test_batched_pipeline_calls_suite_output_hook(adapter, mock_fm, references):
    suite = AdapterExamples()
    suite.assert_output = Mock()
    inputs = [Input(value=3), Input(value=1)]
    suite.test_pipeline_batched(adapter, (inputs, references), mock_fm)
    first, second = references if references is not None else (None, None)
    assert suite.assert_output.call_args_list == [
        call(inputs[0], Output(value=4), first),
        call(inputs[1], Output(value=2), second),
    ]


@pytest.mark.parametrize("references", [[], [Output(value=2), Output(value=2)]])
def test_assert_pipeline_rejects_unpaired_references(adapter, references):
    with pytest.raises(AssertionError, match="one entry per input"):
        assert_pipeline(adapter, [Input(value=1)], references)


def test_assert_pipeline_rejects_missing_reference_in_list(adapter):
    with pytest.raises(
        AssertionError, match="Reference output does not match output_schema"
    ):
        assert_pipeline(adapter, [Input(value=1)], [None])


def test_rejects_wrong_reference_type(adapter, mock_fm):
    with pytest.raises(AssertionError, match="Reference output does not match"):
        AdapterExamples().test_pipeline(
            adapter, (Input(value=1), Input(value=2)), mock_fm
        )


def test_pipeline_rejects_bypassing_the_model(adapter, monkeypatch, mock_fm):
    monkeypatch.setattr(Adapter, "_forward", lambda self, values: values + 1)
    with pytest.raises(AssertionError, match="to have been called"):
        AdapterExamples().test_pipeline(
            adapter, (Input(value=1), Output(value=2)), mock_fm
        )


def test_pipeline_allows_multiple_model_calls(adapter, monkeypatch, mock_fm):
    def forward(self, values):
        return self.fm(self.fm(values)) + 1

    monkeypatch.setattr(Adapter, "_forward", forward)
    AdapterExamples().test_pipeline(adapter, (Input(value=1), Output(value=2)), mock_fm)


def test_pipeline_allows_deferred_model_calls(adapter, monkeypatch, mock_fm):
    def forward(self, values):
        yield from self.fm(values) + 1

    monkeypatch.setattr(Adapter, "_forward", forward)
    AdapterExamples().test_pipeline(adapter, (Input(value=1), Output(value=2)), mock_fm)


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_pipeline_handles_meta_failures_automatically(adapter, mock_fm, device):
    adapter.device = torch.device(device)
    mock_fm.side_effect = RuntimeError("Tensor.item() cannot be called on meta tensors")
    expected = pytest.skip.Exception if device == "meta" else RuntimeError
    with pytest.raises(expected):
        AdapterExamples().test_pipeline(adapter, (Input(value=1), None), mock_fm)


def test_preprocess_checks_nested_tensors(adapter, monkeypatch):
    def preprocess(self, inputs):
        return {"nested": [SimpleNamespace(tensor=torch.empty(1, device="meta"))]}

    monkeypatch.setattr(Adapter, "preprocess", preprocess)
    with pytest.raises(AssertionError, match="expected tensor on cpu, got meta"):
        AdapterExamples().test_preprocess_device(
            adapter, [Input(value=1)], torch.device("cpu")
        )


def test_preprocess_moves_parameters_and_buffers_to_fake_device(adapter):
    adapter.fm = torch.nn.Linear(1, 1)
    adapter.fm.register_buffer("offset", torch.tensor(1.0))
    AdapterExamples().test_preprocess_device(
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
    suite = AdapterExamples()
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
        AdapterExamples().test_preprocess_device(
            adapter, [Input(value=1)], torch.device(device)
        )
    assert caught.value is error


def test_custom_tests_can_handle_meta_errors():
    suite = AdapterExamples()
    with suite.handle_meta_errors():
        assert torch.ones(1).item() == 1
    with pytest.raises(pytest.skip.Exception, match="Meta operation is unsupported"):
        with suite.handle_meta_errors():
            torch.ones(1, device="meta").item()


def test_handle_meta_errors_overrides_the_suite_default():
    class StrictSuite(AdapterExamples):
        default_meta_error_action = "error"

    suite = StrictSuite()
    error = RuntimeError("Tensor.item() cannot be called on meta tensors")
    with pytest.raises(RuntimeError) as caught, suite.handle_meta_errors(action=None):
        raise error
    assert caught.value is error

    with suite.handle_meta_errors(action="ignore"):
        raise error
    with pytest.raises(pytest.skip.Exception), suite.handle_meta_errors(action="skip"):
        raise error


def test_ignore_default_handles_inherited_preprocess_and_inference(
    adapter, monkeypatch, mock_fm
):
    class IgnoreMetaErrors(AdapterExamples):
        default_meta_error_action = "ignore"

    error = NotImplementedError("Cannot copy out of meta tensor; no data!")
    monkeypatch.setattr(Adapter, "preprocess", Mock(side_effect=error))
    suite = IgnoreMetaErrors()
    device = torch.device("meta")
    suite.test_preprocess_device(adapter, [Input(value=1)], device)
    suite.test_pipeline(adapter, (Input(value=1), None), mock_fm)
    suite.test_pipeline_batched(adapter, ([Input(value=1)], None), mock_fm)
    suite.test_inference_transfer(adapter, ([Input(value=1)], None), device, mock_fm)
    with (
        pytest.raises(NotImplementedError) as caught,
        suite.handle_meta_errors(device, action="error"),
    ):
        raise error
    assert caught.value is error


@pytest.mark.parametrize(
    ("device", "error"),
    [
        ("cpu", RuntimeError("Tensor.item() cannot be called on meta tensors")),
        ("meta", RuntimeError("invalid model shape")),
    ],
)
def test_ignore_preserves_other_errors(device, error):
    with pytest.raises(RuntimeError) as caught:
        with AdapterExamples().handle_meta_errors(
            torch.device(device), action="ignore"
        ):
            raise error
    assert caught.value is error


def test_invalid_meta_error_action(tmp_path):
    suite = AdapterExamples()
    with pytest.raises(ValueError, match="Unknown meta error action"):
        with suite.handle_meta_errors(action="invalid"):
            pass
    suite.default_meta_error_action = None
    with pytest.raises(AssertionError, match="default_meta_error_action"):
        suite.test_configuration(tmp_path)


@pytest.mark.parametrize("device", [None, "meta", "cpu", "cuda"])
def test_handle_meta_errors_respects_the_selected_device(device):
    target = torch.device(device) if device is not None else None
    expected = pytest.skip.Exception if device in (None, "meta") else RuntimeError
    with pytest.raises(expected):
        with AdapterExamples().handle_meta_errors(target):
            raise RuntimeError("Tensor.item() cannot be called on meta tensors")


def test_preprocess_allows_cpu_tensors(adapter, monkeypatch):
    def preprocess(self, inputs):
        return torch.tensor([item.value for item in inputs], device="cpu")

    monkeypatch.setattr(Adapter, "preprocess", preprocess)
    AdapterExamples().test_preprocess_device(
        adapter, [Input(value=1)], torch.device("meta")
    )


def test_transfer_to_meta_checks_parameters_and_buffers(adapter):
    adapter.fm.register_parameter("weight", torch.nn.Parameter(torch.ones(1)))
    adapter.fm.register_buffer("offset", torch.ones(1))
    AdapterExamples().test_fm_transfer(adapter, torch.device("meta"))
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
    suite = AdapterExamples()
    if target == "cpu":
        with pytest.raises(AssertionError, match=r"value.cache.tensor:.*got meta"):
            suite.test_fm_transfer(adapter, torch.device(target))
    else:
        suite.test_fm_transfer(adapter, torch.device(target))


def test_fm_transfer_allows_cpu_cache(adapter):
    adapter.fm.cache = {"tensor": torch.ones(1)}
    AdapterExamples().test_fm_transfer(adapter, torch.device("meta"))
    assert adapter.fm.cache["tensor"].device == torch.device("cpu")


def test_inference_transfer_allows_cpu_tensors_on_meta_target(
    adapter, monkeypatch, mock_fm
):
    def preprocess(self, inputs):
        return torch.tensor([item.value for item in inputs], device="cpu")

    monkeypatch.setattr(Adapter, "preprocess", preprocess)
    AdapterExamples().test_inference_transfer(
        adapter, ([Input(value=1)], [Output(value=2)]), torch.device("meta"), mock_fm
    )


def test_inference_transfer_skips_unsupported_meta_operations(adapter, mock_fm):
    with pytest.raises(pytest.skip.Exception, match="Meta operation is unsupported"):
        AdapterExamples().test_inference_transfer(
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
        AdapterExamples().test_inference_transfer(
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
        AdapterExamples().test_pipeline(adapter, (Input(value=1), None), mock_fm)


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
        AdapterExamples().test_pipeline(adapter, (Input(value=1), None), mock_fm)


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
        suite.test_configuration(tmp_path)


@pytest.mark.parametrize("method", [None, "", 3])
def test_invalid_forward_method_name(tmp_path, method):
    suite = AdapterExamples()
    suite.fm_forward_method = method
    with pytest.raises(AssertionError, match="fm_forward_method"):
        suite.test_configuration(tmp_path)


def test_invalid_forward_hook(tmp_path):
    suite = AdapterExamples()
    suite.fm_forward = None
    with pytest.raises(AssertionError, match="fm_forward must be callable"):
        suite.test_configuration(tmp_path)


@pytest.mark.parametrize(
    ("examples", "message"),
    [
        ([], "inputs must be a nonempty list"),
        ([1], "inputs must contain Pydantic models"),
        ((Input(value=1),), "must return an input list or an"),
        (([], [], []), "must return an input list or an"),
        ((Input(value=1), [Output(value=1)]), "inputs must be a nonempty list"),
        (([Input(value=1)], []), "one entry per input"),
        (([Input(value=1)], [1]), "outputs must contain Pydantic models"),
        (([Input(value=1)], None), "outputs must be a list"),
        (([Input(value=1)], (Output(value=2),)), "outputs must be a list"),
    ],
)
def test_invalid_example_configuration(tmp_path, examples, message):
    class InvalidExamples(AdapterExamples):
        @pytest.fixture
        def queries(self):
            return examples

    with pytest.raises(AssertionError, match=message):
        InvalidExamples().test_configuration(tmp_path)


def test_invalid_tool_class(tmp_path):
    suite = AdapterExamples()
    suite.tool_class = torch.nn.Identity
    with pytest.raises(
        AssertionError, match="tool_class must be a TorchModuleTool subclass"
    ):
        suite.test_configuration(tmp_path)


def test_model_directory_must_exist(tmp_path):
    with pytest.raises(AssertionError, match="Model directory does not exist"):
        AdapterExamples().test_configuration(tmp_path / "missing")


def test_configuration_reports_multiple_problems_together(tmp_path):
    class InvalidExamples(AdapterExamples):
        max_batch_size = 0

        @pytest.fixture
        def queries(self):
            return [], [Output(value=1)]

    suite = InvalidExamples()
    with pytest.raises(AssertionError) as error:
        suite.test_configuration(tmp_path / "missing")
    message = str(error.value)
    assert "max_batch_size must be a positive integer" in message
    assert "Model directory does not exist" in message
    assert "inputs must be a nonempty list" in message
    assert "outputs must have one entry per input" in message


def test_batch_size_rounding_and_deduplication():
    suite = AdapterExamples()
    assert suite._batch_sizes() == [1, 2]
    suite.max_batch_size = 5
    suite.batch_sizes = [1, 2, 0.5, 1.0]
    assert suite._batch_sizes() == [1, 2, 3, 5]


def test_queries_must_be_collection_safe():
    class RuntimeExamples(AdapterExamples):
        @pytest.fixture
        def queries(self, tmp_path):
            return [Input(value=1)]

    with pytest.raises(pytest.UsageError, match="taking only self"):
        RuntimeExamples()._collect_observations()


def test_empty_inputs_are_rejected():
    class EmptyExamples(AdapterExamples):
        @pytest.fixture
        def queries(self):
            return []

    with pytest.raises(pytest.UsageError, match="inputs must be a nonempty list"):
        EmptyExamples()._collect_observations()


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
