# Testing Reference

`nomad.testing` provides reusable
{external+pytest:ref}`pytest fixtures <how-to-fixtures>` and tests for
{py:class}`~nomad.fm_base_tool.TorchModuleTool` implementations, along with
helpers for inspecting tensors and checking their devices.

```{warning}
Import {py:mod}`nomad.testing` only in test suites where {external+pytest:ref}`pytest <get-started>` is installed.
```

See {doc}`Testing Adapters <../guides/testing>` for worked examples of custom tests,
mocking forward passes, testing multiple model directories, and checking inputs
and outputs.


```{eval-rst}
.. automodule:: nomad.testing
   :members:
   :undoc-members:
   :show-inheritance:
```
