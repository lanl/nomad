# Demo Server

This deployment is the public Nomad demo environment. It uses only code and
model artifacts that can be resolved from the public repository or public model
hubs.

For deployment, Compose, CA-bundle, and observability instructions, see the
[deployment guide](../../docs/deployments/guide.md).

Included tools:

- `nomad_demo.pubchem.search_pubchem`
- `nomad_demo.mist.FinetunedMistModel`
- `nomad_demo.diffunet2.DiffUnet2`

Run the adapter test suites from the repository root:

```bash
uv run --directory container/demo --group test pytest
```

The [tests](test/test_module_tools.py) inherit
`nomad.testing.TorchModuleToolTests` and exercise both adapters with small local
checkpoints. The MIST tests also create a local tokenizer. Model loaders are
patched to load these deterministic models, so tests need no network access or
public model weights. They run on the available accelerator and CPU, checking
batching, device placement, schema types, and reference predictions. Scientific
validation of the published checkpoints requires a separate run with those
weights and representative reference data.

Nomad's default device is patched to CPU for each test. The `device` fixture
covers CPU, PyTorch's `meta` device, and up to two available accelerators.
Preprocessing and model placement are checked after moving to each selected
device. `test_fm_transfer` walks every tensor in the adapter after the move;
`test_inference_transfer` runs `assert_pipeline`. Both permit tensors on the
selected device or CPU. Meta preprocessing and inference cases are skipped when
they encounter a recognized unsupported operation, such as `.item()` or boolean
indexing. Custom tests can use `with self.skip_meta_failures():` for the same
handling; pass the target device to preserve failures on CPU and accelerators.
Real-device pipeline checks still run.

DiffUnet2 runs with both its original `predict_batch` method and a small fake
defined by overriding `fm_forward`. The `mock_fm` fixture records model calls in
both modes for custom assertions.

See the [model builder guide](../../docs/guides/model-builder.md#test-your-adapter)
for fixture setup and batch-size configuration.
