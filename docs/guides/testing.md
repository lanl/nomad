# Testing Adapters

Use {py:class}`nomad.testing.TorchModuleToolTests` to test an adapter locally,
then add checks specific to your model. This page builds on the
[minimal suite](model-builder.md#test-your-adapter); the
{doc}`Testing Reference <../reference/api-testing>` documents every fixture,
helper, and inherited check.

## Shared setup

The examples use `MyModelTool` from the model builder guide: inputs contain a
`molecule` string and outputs contain a numeric `score`. Put this shared base in
`test/test_model_tool.py`, then add the example subclasses you need to that file.
`ModelToolTests` is deliberately not `Test`-prefixed;
{external+pytest:ref}`pytest collects <python test discovery>` its concrete
`Test...` subclasses.

```python
import math
from pathlib import Path

import pytest
import torch

from my_pkg.mcp import MyModelInput, MyModelOutput, MyModelTool
from nomad.testing import TorchModuleToolTests, assert_device


MODELS = Path(__file__).parent / "models"


class ModelToolTests(TorchModuleToolTests):
    tool_class = MyModelTool
    max_batch_size = 5
    batch_sizes = [1, 0.5, 1.0]  # Batch sizes 1, 3, and 5.

    @pytest.fixture
    def model_directory(self) -> Path:
        return MODELS / "my-model-v1"

    @pytest.fixture
    def inputs(self) -> list[MyModelInput]:
        return [MyModelInput(molecule="C"), MyModelInput(molecule="CC")]
```

The `inputs` fixture must be deterministic, nonempty, and take only `self`; it
also runs during collection. `model_directory` and `outputs` run at test setup
and may depend on other fixtures. Batches sample with replacement, so they can
be larger than the example list.

Install [pytest](https://docs.pytest.org) and run the suite from your package
directory:

```bash
uv add --group test pytest
uv run --group test pytest test/test_model_tool.py
```

## Add a custom test

Use the inherited `tool` fixture to load a fresh adapter and `input_batched` to
run a check for each configured batch size. Request `mock_fm` to record model
calls; its default behavior runs the original forward method.

```python
class TestPredictionChecks(ModelToolTests):
    def test_scores_are_finite(self, tool, input_batched, mock_fm):
        predictions = tool.batch(input_batched)
        assert all(math.isfinite(result.score) for result in predictions)
        mock_fm.assert_called()
```

The adapter may invoke the model several times for a batch. Call recording does
not impose a fixed call count.

## Mock the forward pass

Override {py:meth}`fm_forward <nomad.testing.TorchModuleToolTests.fm_forward>`
with a function that returns your model's raw output. Its first argument is the
original bound method, which you can call to delegate part or all of the work.

This example assumes the adapter calls `self.fm(model_inputs)`, where
`model_inputs["input_ids"]` has shape `(batch, tokens)`, and expects a floating
tensor of shape `(batch, 1)`. Adapt the signature and output structure to your
model.

```python
class TestFakePredictions(ModelToolTests):
    def fm_forward(self, forward, model_inputs):
        input_ids = model_inputs["input_ids"]
        return input_ids.new_full(
            (len(input_ids), 1), 0.25, dtype=torch.float32
        )
```

Inherited pipeline tests use this fake through `mock_fm`; preprocessing and
postprocessing still run. The default `forward_modes = ["mock"]` uses the hook,
which delegates to the original method unless you override it. For adapters that
call another method, set `fm_forward_method = "predict_batch"`, for example.
The fake should preserve the expected batch shape and device.

Mocking computation still loads the checkpoint. For examples that also replace
the loader with a small local model, see
{repo_file}`the demo suites <container/demo/test/test_module_tools.py>`.

## Run with and without mocked computation

Set `forward_modes` to run tests using `mock_fm` against both implementations.
In `"real"` mode, the recorder calls the original model method directly; in
`"mock"` mode, it calls your `fm_forward` override.

```python
class TestForwardModes(TestFakePredictions):
    forward_modes = ["real", "mock"]

    def test_prediction_in_each_mode(self, tool, obs, mock_fm, forward_mode):
        item, _ = obs
        result = tool(item)
        assert math.isfinite(result.score)
        if forward_mode == "mock":
            assert result.score == pytest.approx(0.25)

        mock_fm.assert_called()
        model_inputs = mock_fm.call_args.args[0]
        assert model_inputs["input_ids"].shape[0] == 1

    def test_original_without_a_mock(self, tool, obs):
        item, _ = obs
        assert math.isfinite(tool(item).score)
```

`obs` supplies one `(input, expected_output)` pair per example. The first test
runs for each input and mode, and inspects the most recent model call. The
second requests no `mock_fm`, so it runs the original model without wrapping
its forward method. Only tests depending on `forward_mode` are repeated by mode.

For a fake needed in only one custom test, configure the recorder directly:

```python
class TestOneOffFake(ModelToolTests):
    def test_score_conversion(self, tool, obs, mock_fm):
        item, _ = obs
        mock_fm.return_value = torch.tensor([[0.75]], device=tool.device)
        assert tool(item).score == pytest.approx(0.75)
        mock_fm.assert_called()
```

Use `mock_fm.side_effect` instead when the result depends on the call arguments.
To select only cases labelled with the real mode:

```bash
uv run --group test pytest test/test_model_tool.py -k 'TestForwardModes and forward-real'
```

## Check inputs and reference outputs

Return an `outputs` list in the same order as `inputs` to enable inherited
prediction comparisons. Replace these illustrative scores with known results
from your checkpoint.

```python
class TestReferencePredictions(ModelToolTests):
    @pytest.fixture
    def outputs(self) -> list[MyModelOutput]:
        return [MyModelOutput(score=0.25), MyModelOutput(score=0.75)]

    def test_pipeline_and_model_inputs(self, tool, obs_batched, mock_fm):
        inputs, expected = obs_batched
        assert all(item.molecule for item in inputs)
        self.assert_pipeline(tool, inputs, expected, mock_fm)
        model_inputs = mock_fm.call_args.args[0]
        assert model_inputs["input_ids"].dtype == torch.long
```

{py:meth}`assert_pipeline <nomad.testing.TorchModuleToolTests.assert_pipeline>`
checks input and output schema types, tensor devices, output count, reference
values, and that the model was invoked. It also handles recognized meta errors.
If you omit `outputs`, value comparisons are omitted and the other checks still
run. When real and fake predictions differ, `outputs` can depend on the
`forward_mode` fixture to provide the appropriate references.

To use model-specific tolerances, override the comparison method with
{py:func}`pytest.approx`:

```python
class TestPredictionTolerance(TestReferencePredictions):
    def assert_output_equal(self, actual, expected):
        assert actual.score == pytest.approx(expected.score, rel=1e-3, abs=1e-6)
```

## Test more than one model directory

{external+pytest:ref}`Parameterize <fixture-parametrize>` `model_directory` with
{py:func}`pytest.fixture`. The inherited model tests run for
each checkpoint, combined with their input, batch, device, and forward-mode
parameters. This example also reads a separate reference file per checkpoint:

```python
import json


class TestMultipleCheckpoints(ModelToolTests):
    @pytest.fixture(params=["my-model-v1", "my-model-v2"])
    def model_directory(self, request) -> Path:
        return MODELS / request.param

    @pytest.fixture
    def outputs(self, model_directory) -> list[MyModelOutput]:
        references = json.loads(
            (model_directory / "expected.json").read_text(encoding="utf-8")
        )
        return [MyModelOutput.model_validate(value) for value in references]
```

Each `expected.json` contains one output per shared input, in order:

```json
[{"score": 0.25}, {"score": 0.75}]
```

Keep `inputs` independent of fixtures. Use separate test subclasses when models
need different input schemas or example sets. To diagnose suite configuration
without loading the adapters:

```bash
uv run --group test pytest test/test_model_tool.py -k test_configuration
```

## Add device-aware preprocessing checks

The `device` fixture covers CPU, meta, and up to two available accelerators.
Move the model and update `tool.device` before checking preprocessing:

```python
class TestPreprocessing(ModelToolTests):
    def test_token_batch(self, tool, input_batched, device):
        tool.fm = tool.fm.to(device)
        tool.device = device
        with self.skip_meta_failures(device):
            encoded = tool.preprocess(input_batched)
            assert_device(encoded, [device, torch.device("cpu")])
            assert encoded["input_ids"].shape[0] == len(input_batched)
            assert encoded["input_ids"].dtype == torch.long
```

{py:meth}`skip_meta_failures <nomad.testing.TorchModuleToolTests.skip_meta_failures>`
skips recognized operations that require data unavailable on meta tensors. With
a CPU or accelerator device, errors propagate normally. Use
{py:func}`nomad.testing.tensors` to inspect individual tensors in nested objects.

## Save prediction plots and HDF5 files

Add the plotting and file-writing libraries to your package's test dependencies:

```bash
uv add --group test matplotlib h5py
```

Use {external+pytest:ref}`tmp_path <tmp_path>` for a separate directory per test
case, including parameterized
cases and parallel workers. This example saves real predictions as both a PNG
plot and an HDF5 file containing the scores, inputs, and test metadata. The Agg
canvas renders without a display.

```python
import h5py
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


class TestPredictionArtifacts(ModelToolTests):
    forward_modes = ["real"]

    def test_save_predictions(
        self, tool, input_batched, mock_fm, model_directory,
        forward_mode, tmp_path, request,
    ):
        predictions = tool.batch(input_batched)
        scores = [prediction.score for prediction in predictions]
        molecules = [item.molecule for item in input_batched]

        with h5py.File(tmp_path / "predictions.h5", "w") as h5:
            h5.attrs["model_directory"] = str(model_directory)
            h5.attrs["forward_mode"] = forward_mode
            h5.attrs["device"] = str(tool.device)
            h5.attrs["test"] = request.node.nodeid
            h5.create_dataset("scores", data=scores)
            h5.create_dataset(
                "molecules", data=molecules, dtype=h5py.string_dtype("utf-8")
            )

        figure = Figure(figsize=(6, 3), layout="constrained")
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        axis.bar(range(len(scores)), scores)
        axis.set_xticks(range(len(molecules)), molecules)
        axis.set(xlabel="Molecule", ylabel="Predicted score")
        figure.savefig(tmp_path / "predictions.png")

        # Write artifacts before checking values so failures remain inspectable.
        assert len(predictions) == len(input_batched)
        assert all(math.isfinite(score) for score in scores)
        mock_fm.assert_called()
```

Choose a dedicated temporary base directory to find the files after the run:

```bash
uv run --group test pytest test/test_model_tool.py \
    -k test_save_predictions --basetemp=.pytest-artifacts
```

The {external+pytest:ref}`pytest temporary-directory rules <tmp_path handling>`
clear the chosen `--basetemp` directory at the next run. Collect the
files below `.pytest-artifacts/` as CI artifacts if you want to retain them.
HDF5 stores the numeric data; the PNG is the rendered plot.

For adapters that return {py:class}`nomad.well_format.WellFormat`, save the full
scientific fields with `prediction.to_file(tmp_path / "prediction.h5")` instead
of assembling datasets by hand. See
{py:meth}`WellFormat.to_file <nomad.well_format.WellFormat.to_file>` and
{py:meth}`WellFormat.from_file <nomad.well_format.WellFormat.from_file>` for the
HDF5 write/read API.
