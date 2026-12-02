# Testing Adapters

Use {py:class}`nomad.testing.TorchModuleToolTests` to test an adapter locally,
then add checks specific to your model. This page builds on the
[minimal suite](model-builder.md#test-your-adapter); the
{doc}`Testing Reference <../reference/api-testing>` documents every fixture,
helper, and inherited check.

## Shared setup

The examples use a small {repo_file}`adapter <container/demo/test/examples/example_model.py>`
that accepts a `molecule` string and returns a numeric `score`. Its
{repo_file}`model_directories fixture <container/demo/test/examples/conftest.py>` creates
two local checkpoints with known predictions. For your model, import your
adapter and return its checkpoint path from `model_directory`.

`ModelToolTests` is deliberately not `Test`-prefixed;
{external+pytest:ref}`pytest collects <python test discovery>` its concrete
`Test...` subclasses.

```{literalinclude} ../../container/demo/test/examples/test_model_tool.py
:language: python
:start-at: import json
:end-before: class TestPredictionChecks
```

The `inputs` fixture must be deterministic, nonempty, and take only `self`; it
also runs during collection. `model_directory` and `outputs` run at test setup
and may depend on other fixtures. Batches sample with replacement, so they can
be larger than the example list.

Run these [pytest](https://docs.pytest.org) examples from the repository root:

```bash
uv run --directory container/demo --group test pytest test/examples
```

## Add a custom test

Use the inherited `tool` fixture to load a fresh adapter and `input_batched` to
run a check for each configured batch size. Request `mock_fm` to record model
calls; its default behavior runs the original forward method.

```{literalinclude} ../../container/demo/test/examples/test_model_tool.py
:language: python
:pyobject: TestPredictionChecks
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

```{literalinclude} ../../container/demo/test/examples/test_model_tool.py
:language: python
:pyobject: TestFakePredictions
```

Inherited pipeline tests use this fake through `mock_fm`; preprocessing and
postprocessing still run. The default `forward_modes = ["mock"]` uses the hook,
which delegates to the original method unless you override it. For adapters that
call another method, set `fm_forward_method = "predict_batch"`, for example.
The fake should preserve the expected batch shape and device.

Mocking computation still loads the checkpoint. For examples that also replace
the loader with a small local model, see
{repo_file}`the MIST suite <container/demo/test/test_mist.py>` and
{repo_file}`the DiffUnet2 suite <container/demo/test/test_diffunet2.py>`.

## Run with and without mocked computation

Set `forward_modes` to run tests using `mock_fm` against both implementations.
In `"real"` mode, the recorder calls the original model method directly; in
`"mock"` mode, it calls your `fm_forward` override.

```{literalinclude} ../../container/demo/test/examples/test_model_tool.py
:language: python
:pyobject: TestForwardModes
```

`obs` supplies one `(input, expected_output)` pair per example. The first test
runs for each input and mode, and inspects the most recent model call. The
second requests no `mock_fm`, so it runs the original model without wrapping
its forward method. Only tests depending on `forward_mode` are repeated by mode.

For a fake needed in only one custom test, configure the recorder directly:

```{literalinclude} ../../container/demo/test/examples/test_model_tool.py
:language: python
:pyobject: TestOneOffFake
```

Use `mock_fm.side_effect` instead when the result depends on the call arguments.
To select only cases labelled with the real mode:

```bash
uv run --directory container/demo --group test pytest test/examples \
    -k 'TestForwardModes and forward-real'
```

## Check inputs and reference outputs

Return an `outputs` list in the same order as `inputs` to enable inherited
prediction comparisons. Replace these illustrative scores with known results
from your checkpoint.

```{literalinclude} ../../container/demo/test/examples/test_model_tool.py
:language: python
:pyobject: TestReferencePredictions
```

{py:meth}`assert_pipeline <nomad.testing.TorchModuleToolTests.assert_pipeline>`
checks input and output schema types, tensor devices, output count, reference
values, and that the model was invoked. It also handles recognized meta errors.
If you omit `outputs`, value comparisons are omitted and the other checks still
run. When real and fake predictions differ, `outputs` can depend on the
`forward_mode` fixture to provide the appropriate references.

To use model-specific tolerances, override the comparison method with
{py:func}`pytest.approx`:

```{literalinclude} ../../container/demo/test/examples/test_model_tool.py
:language: python
:pyobject: TestPredictionTolerance
```

## Test more than one model directory

{external+pytest:ref}`Parameterize <fixture-parametrize>` `model_directory` with
{py:func}`pytest.fixture`. The inherited model tests run for
each checkpoint, combined with their input, batch, device, and forward-mode
parameters. This example also reads a separate reference file per checkpoint:

```{literalinclude} ../../container/demo/test/examples/test_model_tool.py
:language: python
:pyobject: TestMultipleCheckpoints
```

Each `expected.json` contains one output per shared input, in order:

```json
[{"score": 0.25}, {"score": 0.75}]
```

Keep `inputs` independent of fixtures. Use separate test subclasses when models
need different input schemas or example sets. To diagnose suite configuration
without loading the adapters:

```bash
uv run --directory container/demo --group test pytest test/examples -k test_configuration
```

## Fetch a hosted model

Use {py:class}`nomad.hub.RepoSpec` in `model_directory` to download a checkpoint
or reuse its cache. `RepoSpec.parse(spec).pull()` returns a `Path` for any
[supported model source](../reference/api-hub.md), including Hugging Face, Git,
ORAS, and local directories.

This example pairs the demo's
{repo_file}`MIST adapter <container/demo/src/nomad_demo/mist.py>` with the
[MIST ESOL checkpoint](https://huggingface.co/mist-models/mist-28M-kcwb9le5-esol)
for aqueous solubility. The revision pins the weights and model code; choose
another compatible checkpoint from [mist-models](https://huggingface.co/mist-models)
by changing the source. A session-scoped fixture resolves the checkpoint once
per test session while the inherited `tool` fixture loads a fresh adapter for
each test.

```{literalinclude} ../../container/demo/examples/test_mist_hosted.py
:language: python
:start-at: import math
```

Run it from the repository root in the demo environment, which includes MIST's
dependencies. The first run downloads the checkpoint:

```bash
uv run --directory container/demo --group test pytest examples/test_mist_hosted.py
```

To test several hosted checkpoints, parameterize `model_directory` as above
and return `RepoSpec.parse(request.param).pull()` for each source string.

## Add device-aware preprocessing checks

The `device` fixture covers CPU, meta, and up to two available accelerators.
Move the model and update `tool.device` before checking preprocessing:

```{literalinclude} ../../container/demo/test/examples/test_model_tool.py
:language: python
:pyobject: TestPreprocessing
```

{py:meth}`skip_meta_failures <nomad.testing.TorchModuleToolTests.skip_meta_failures>`
skips recognized operations that require data unavailable on meta tensors. With
a CPU or accelerator device, errors propagate normally. Use
{py:func}`nomad.testing.tensors` to inspect individual tensors in nested objects.

## Save prediction plots and HDF5 files

Add the plotting and file-writing libraries to your test dependencies:

```bash
uv add --group test matplotlib h5py
```

Use {external+pytest:ref}`tmp_path <tmp_path>` for a separate directory per test
case, including parameterized cases and parallel workers. This example saves
real predictions as both a PNG
plot and an HDF5 file containing the scores, inputs, and test metadata. The Agg
canvas renders without a display.

```{literalinclude} ../../container/demo/test/examples/test_model_tool.py
:language: python
:pyobject: TestPredictionArtifacts
```

Choose a dedicated temporary base directory to find the files after the run:

```bash
uv run --directory container/demo --group test pytest test/examples \
    -k test_save_predictions --basetemp=.pytest-artifacts
```

The {external+pytest:ref}`pytest temporary-directory rules <tmp_path handling>`
clear the chosen `--basetemp` directory at the next run. Collect the
files below `container/demo/.pytest-artifacts/` as CI artifacts if you want to
retain them.
HDF5 stores the numeric data; the PNG is the rendered plot.

For adapters that return {py:class}`nomad.well_format.WellFormat`, save the full
scientific fields with `prediction.to_file(tmp_path / "prediction.h5")` instead
of assembling datasets by hand. See
{py:meth}`WellFormat.to_file <nomad.well_format.WellFormat.to_file>` and
{py:meth}`WellFormat.from_file <nomad.well_format.WellFormat.from_file>` for the
HDF5 write/read API.
