# Testing Reference

`nomad.testing` provides reusable
{external+pytest:ref}`pytest fixtures <how-to-fixtures>` and tests for
{py:class}`~nomad.fm_base_tool.TorchModuleTool` implementations, along with
helpers for inspecting tensors and checking their devices. Import this module
in test suites where [pytest](https://docs.pytest.org) is installed.

See {doc}`Testing Adapters <../guides/testing>` for worked examples of custom tests,
mocking forward passes, running real and mocked inference, testing multiple model
directories, checking inputs and outputs, and saving plots and HDF5 predictions.
The [model builder guide](../guides/model-builder.md#test-your-adapter) has the
minimal setup.

## API

```{eval-rst}
.. automodule:: nomad.testing
   :members:
   :undoc-members:
   :show-inheritance:
```
