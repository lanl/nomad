---
card:
  title: Testing Adapters
  image: /_static/start-here/testing.svg
  alt: An adapter chip connected to three passing test checkmarks.
  subtitle: Testing Guide for Nomad Adapters
  description: Test your {py:class}`~nomad.fm_base_tool.TorchModuleTool` with pytest and {py:class}`~nomad.testing.TorchModuleToolTests`.
---

# Testing Adapters

Instances of {py:class}`TorchModuleTool <nomad.fm_base_tool.TorchModuleTool>`
are expected to conform to the {doc}`Adapter Specification
</deployments/deployment-spec>`. To assist in this, Nomad provides
{py:class}`~nomad.testing.TorchModuleToolTests`, an extensible [pytest test
class](https://docs.pytest.org/en/stable/getting-started.html#group-multiple-tests-in-a-class)
for validating the behavior of an adapter. This guide uses
{py:class}`~nomad.testing.TorchModuleToolTests` to validate an adapter for an
{repo_file}`MNIST classifier <docs/examples/mnist/model.py>`.

## Prerequisites

Before starting, make sure you have {external+pytest:ref}`installed pytest <installation>`
and can do the following:

1. Add a {external+pytest:ref}`new test <simpletest>` to a pytest test suite.
2. Run a {external+pytest:ref}`test suite with pytest <usage>`.
3. Run commands in your project environment with {uv}`uv run <concepts/projects/run/>`.
4. [Clone](https://docs.github.com/en/repositories/creating-and-managing-repositories/cloning-a-repository) the [Nomad repository](https://github.com/lanl/nomad) to your machine.

## Testing an Adapter

### Minimal Test Suite

The following is a minimal pytest module for a Nomad adapter.

```python
from pathlib import Path

import pytest

from my_pkg.mcp import MyModelInput, MyModelTool
from nomad.testing import TorchModuleToolTests


class TestMyModelTool(TorchModuleToolTests):
    # tool_class is the adapter class to be tested
    tool_class = MyModelTool

    @pytest.fixture
    def model_directory(self) -> Path:
        # This should return a `Path` pointing to a model directory for your
        # adapter this will be used to instantiate your adapter using
        # MyModelTool.from_pretrained(model_directory)
        return Path(__file__).parent / "models" / "my-model-v1"

    @pytest.fixture
    def queries(self) -> list[MyModelInput]:
        # A list of inputs for your adapter
        # These will be used to construct batched inputs of varying sizes
        return [MyModelInput(molecule="C"), MyModelInput(molecule="CC")]
```

```{warning}
Pytest calls {py:meth}`~nomad.testing.TorchModuleToolTests.queries` during collection.
Give it only `self` and return examples in a stable order. Keep checkpoint setup in
{py:meth}`~nomad.testing.TorchModuleToolTests.model_directory`.
```

### A Test Suite for an MNIST Adapter

The {repo_file}`MNIST adapter <docs/examples/mnist/adapter.py>` classifies images of
handwritten digits. The model takes batches of 28 × 28 grayscale images and
returns ten logits per image, one for each possible digit. The adapter accepts
each image as a `DigitInput` and returns a `Digit` with the predicted digit
and its full list of logits.

`DigitInput.image` uses {py:data}`~nomad.well_format.Tensor` to serialize the
image as a base64-encoded string for the JSON arguments of an
{mcp}`MCP tool call <specification/latest/server/tools#calling-tools>`.
Since each prediction has only ten logits, `Digit.logits` uses a Python list of floats.

The {repo_file}`basic test suite <docs/examples/mnist/test_mnist_adapter.py>`
passes randomly generated images through the adapter and checks that each
predicted digit is between 0 and 9 and that each output has ten logits.
These checks apply even to a randomly initialized model. Evaluating classification
accuracy would require labeled images.

:::{dropdown} PyTorch Model

```{literalinclude} ../examples/mnist/model.py
:language: python
:pyobject: ClassifyDigit
```
:::

:::{dropdown} Nomad Adapter

```{literalinclude} ../examples/mnist/adapter.py
:language: python
```
:::

:::{dropdown} Test Suite using TorchModuleToolTests

```{literalinclude} ../examples/mnist/test_mnist_adapter.py
:language: python
```
:::

:::{dropdown} Try this example

```bash
uv run --group test pytest docs/examples/mnist/test_mnist_adapter.py
```
:::

## Extending TorchModuleToolTests

The [built-in test cases](#built-in-test-cases) can be extended by adding
{external+pytest:ref}`test methods <python test discovery>` to the class from
the [minimal test suite](#minimal-test-suite). Use
{py:meth}`~nomad.testing.TorchModuleToolTests.input` for a single input or
{py:meth}`~nomad.testing.TorchModuleToolTests.obs` for an `(input, expected_output)`
pair. The expected output is `None` when
{py:meth}`~nomad.testing.TorchModuleToolTests.queries` supplies only inputs.

The runnable examples use the
{repo_file}`demo adapter <container/demo/test/examples/example_model.py>` and the
{repo_file}`model_directories fixture <container/demo/test/examples/conftest.py>`,
which creates the local checkpoints.

```{literalinclude} ../../container/demo/test/examples/test_model_tool.py
:language: python
:pyobject: TestPredictionChecks
```

### Built-in Test Cases

{py:class}`~nomad.testing.TorchModuleToolTests` evaluates an adapter by running the following test
cases:

```{method-summary} nomad.testing.TorchModuleToolTests
    :match: test_*
    :header: Test, Description
```

### Built-in Fixtures

{py:class}`~nomad.testing.TorchModuleToolTests` provides several
{external+pytest:ref}`fixtures <fixtures>` for parametrizing added tests.
See the pytest guide to {external+pytest:ref}`parametrizing fixtures <fixture-parametrize>`
for details.


```{method-summary} nomad.testing.TorchModuleToolTests
    :decorator: pytest.fixture
    :header: Fixture, Description

```

### Built-in Assertions

Use {py:func}`~nomad.testing.assert_pipeline` to check schemas, tensor devices,
and output counts. Use {py:func}`~nomad.testing.assert_device` to check tensor
placement directly. Override {py:meth}`~nomad.testing.TorchModuleToolTests.assert_output`
to add checks specific to your adapter.

```{eval-rst}
.. py:currentmodule:: nomad.testing
.. autosummary::
    :signatures: none

    assert_pipeline
    assert_device
    TorchModuleToolTests.assert_output
```

### Viewing the Test Suite

{py:class}`~nomad.testing.TorchModuleToolTests` uses [fixtures](#built-in-fixtures)
to parametrize its [built-in test cases](#built-in-test-cases), so one test method
can produce several collected tests.

Use pytest’s {external+pytest:option}`--collect-only` with the
{external+pytest:ref}`node ID of a test class <select-tests>` to list its tests.
Add {external+pytest:option}`-q` to show one test ID per line.

:::{dropdown} Try this example

From the Nomad repository root, this command lists the cases for `TestHostedMistModel` in
{repo_file}`test_mist_hosted.py <container/demo/test/test_mist_hosted.py>`.

```shell
uv run --directory container/demo --group test pytest --collect-only -q \
    test/test_mist_hosted.py::TestHostedMistModel
```
:::

## Examples

The {repo_file}`MNIST example tests <docs/examples/mnist/test_mnist_examples.py>`
show how to customize {py:class}`~nomad.testing.TorchModuleToolTests` with pytest.

### Disable a Built-in Test

Set an inherited test method to `None` in your adapter's test class to omit it
from pytest collection. For example, if your runner has memory for only one copy
of the model, disable the {py:meth}`repeated-loading test
<nomad.testing.TorchModuleToolTests.test_from_pretrained_multiple_times>`.

```{literalinclude} ../examples/mnist/test_mnist_examples.py
:language: python
:pyobject: TestWithoutRepeatedLoading
```

:::{dropdown} Try this example

List the loading tests for this class. Pytest collects only `test_from_pretrained`.

```bash
uv run --group test pytest --collect-only -q docs/examples/mnist/test_mnist_examples.py::TestWithoutRepeatedLoading -k test_from_pretrained
```
:::

### Check Adapter Outputs

{py:class}`~nomad.testing.TorchModuleToolTests` calls
{py:meth}`~nomad.testing.TorchModuleToolTests.assert_output` for each prediction.
By default, the hook does nothing. Override it to check prediction values.

```{literalinclude} ../examples/mnist/test_mnist_examples.py
:language: python
:pyobject: TestCheckOutputs
```

```{tip}
Avoid testing for the *quality* or *accuracy* of the output, as that's a function of the model and not the adapter.
Instead, focus on invariants: what is true about the output even for a randomly initialized model.
```

:::{dropdown} Try this example

```bash
uv run --group test pytest docs/examples/mnist/test_mnist_examples.py::TestCheckOutputs
```
:::


When {py:meth}`~nomad.testing.TorchModuleToolTests.queries` returns reference outputs,
{py:meth}`~nomad.testing.TorchModuleToolTests.assert_output` can compare each prediction
with its reference.

```{literalinclude} ../examples/mnist/test_mnist_examples.py
:language: python
:pyobject: TestReferencePredictions
```

```{warning}
Remember, if the {py:meth}`torch.nn.Module.forward` has been mocked,
`output` will be the result using the {py:meth}`mocked forward pass
<TorchModuleToolTests.fm_forward>`.
```


:::{dropdown} Try this example

```bash
uv run --group test pytest docs/examples/mnist/test_mnist_examples.py::TestReferencePredictions
```
:::

### Test More Than One Model Directory

{external+pytest:ref}`Parameterize <fixture-parametrize>` {py:meth}`~nomad.testing.TorchModuleToolTests.model_directory` with
{py:func}`pytest.fixture` to run the test suite against multiple models.

```{literalinclude} ../examples/mnist/test_mnist_examples.py
:language: python
:pyobject: TestMultipleCheckpoints
```

:::{dropdown} Try this example

From the Nomad repository root, check the suite configuration without loading the adapters.

```bash
uv run --group test pytest docs/examples/mnist/test_mnist_examples.py::TestMultipleCheckpoints::test_configuration
```
:::

(test-a-published-model)=
### Test a Published Model

Pass a {doc}`supported model source </reference/api-hub>` to
{py:meth}`RepoSpec.parse <nomad.hub.RepoSpec.parse>`, then call
{py:meth}`pull <nomad.hub.RepoSpec.pull>` to get the local {py:class}`~pathlib.Path`.
Nomad caches remote sources such as Hugging Face, Git LFS, and ORAS, and also
accepts local directories.

The example below loads the [MIST-28M ESOL checkpoint](https://huggingface.co/mist-models/mist-28M-kcwb9le5-esol).
The published version of [test_mist_hosted.py][published-mist-test] pins the checkpoint to a specific revision.

[published-mist-test]: https://github.com/lanl/nomad/blob/6fb11947698e34e2e319c517d78d4ef68fe7d7f4/container/demo/examples/test_mist_hosted.py

```{literalinclude} ../../container/demo/test/test_mist_hosted.py
:language: python
:pyobject: TestHostedMistModel
```

:::{dropdown} Try this example

Run this command from the repository root.

```bash
uv run --directory container/demo --group test pytest test/test_mist_hosted.py
```
:::

### Handle Meta Device Limitations

{py:class}`~nomad.testing.TorchModuleToolTests` uses {external+torch:doc}`meta devices <meta>`
to check tensor placement when the suite changes
{py:attr}`tool.device <nomad.fm_base_tool.TorchModuleTool.device>`.
Operations that need tensor values can raise errors on {external+torch:doc}`meta devices <meta>`.
The {py:meth}`~nomad.testing.TorchModuleToolTests.handle_meta_errors`
{external+python:ref}`context manager <typecontextmanager>` by default marks the test as
{external+pytest:py:func}`skipped <pytest.skip>` when it recognizes an unsupported meta operation.

Set {py:attr}`~nomad.testing.TorchModuleToolTests.default_meta_error_action` on the
test class to choose a suite-wide action. Pass `action="ignore"` to resume after
the block or `action="error"` to re-raise the exception. Passing `None` uses the
class setting, which defaults to `"skip"`.

```{literalinclude} ../examples/mnist/test_mnist_examples.py
:language: python
:pyobject: TestMetaDevice
```

Pass `device` to {py:meth}`~nomad.testing.TorchModuleToolTests.handle_meta_errors`
to limit error handling to tests running on the meta device. If you omit it,
the context manager identifies meta errors by their exception type and message.

The suite runs device tests on CPU, on the meta device, and on up to two
available accelerators. If the model uses an unsupported meta operation, you
can let the affected meta cases skip. CPU and accelerator cases still run.
If the operation is in the forward pass, you can also override
{py:meth}`~nomad.testing.TorchModuleToolTests.fm_forward` to mock it.

:::{dropdown} Try this example

```bash
uv run --group test pytest -rs docs/examples/mnist/test_mnist_examples.py::TestMetaDevice::test_pixel_range
```
:::

### Mock the Forward Pass

A {external+python:doc}`mock <library/unittest.mock>` stands in for another object
during a test. For example, it can give a slow or stochastic forward pass a
predictable result. See Python’s {external+python:doc}`mock examples
<library/unittest.mock-examples>` for an introduction.

The built-in pipeline tests use {py:meth}`~nomad.testing.TorchModuleToolTests.mock_fm`
to wrap the model’s {py:meth}`torch.nn.Module.forward` method. By default, the
mock calls the original method. Override
{py:meth}`~nomad.testing.TorchModuleToolTests.fm_forward` to supply a result.

```{literalinclude} ../examples/mnist/test_mnist_examples.py
:language: python
:pyobject: TestWithMockForward
:end-before: def test_predicts_seven
```
```{warning}
A bad mock can make a broken adapter pass. Match the real forward pass’s
return structure, batch shape, and device so the test exercises the same
postprocessing as the real model.
```

:::{dropdown} Try this example

From the Nomad repository root, run the suite with the custom forward pass.

```bash
uv run --group test pytest docs/examples/mnist/test_mnist_examples.py::TestWithMockForward
```
:::

### Adding Tests with a Mocked Forward

To add a test using the mocked forward pass, include the {py:meth}`~nomad.testing.TorchModuleToolTests.mock_fm` fixture as a test argument:

```{literalinclude} ../examples/mnist/test_mnist_examples.py
:language: python
:pyobject: TestWithMockForward.test_predicts_seven
```

Tests that do not include the {py:meth}`~nomad.testing.TorchModuleToolTests.mock_fm` fixture will run without the mock applied:

```{literalinclude} ../examples/mnist/test_mnist_examples.py
:language: python
:pyobject: TestWithMockForward.test_predicts_unmocked
```

:::{dropdown} Try this example

From the Nomad repository root, run both tests.

```bash
uv run --group test pytest docs/examples/mnist/test_mnist_examples.py::TestWithMockForward -k test_predicts
```
:::

## Other Resources

- {external+pytest:doc}`Asserting behavior <how-to/assert>`
- {external+pytest:doc}`Good Integration Practices <explanation/goodpractices>`
- [Parallel Testing with pytest-xdist](https://pytest-xdist.readthedocs.io/en/stable/)
- {external+torch:doc}`PyTorch Testing Helper <testing>`
