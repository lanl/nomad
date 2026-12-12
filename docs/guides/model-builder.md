---
card:
  title: Model Builder
  image: /_static/start-here/model-builder.svg
  alt: A model packaged as a cube, connecting inputs to outputs.
  subtitle: Serve your own model
  description: Wrap your model in a {py:class}`~nomad.fm_base_tool.TorchModuleTool` and serve it with Nomad.
---

# Hosting a SciFM with Nomad

This guide walks through the shortest credible path from a scientific model to
a running Nomad tool. The goal is to package the model code, describe it in
`nomad.yml`, and verify that Nomad can start the server and expose the tool
through MCP.

By the end of the guide, `nomad serve ...` should start cleanly, your tool
should appear in [MCP Inspector][], and a test invocation should return output.

:::::{dropdown} Agent Skill
:color: muted

The [Connect SciFM to Nomad skill](../deployments/agent-skills.md#connect-scifm-to-nomad)
guides your preferred agent through connecting a SciFM to Nomad:

1. Install [Codex][codex],
   [Claude Code][claude-code],
   [URSA][ursa], or your coding agent of choice.
2. Start the agent from your model's code folder.
3. Ask the agent to install the skill with this prompt:

   ```text
   Download the skill from
   https://github.com/lanl/nomad/tree/main/skills/connect-scifm-to-nomad,
   resolve any symlinked references, and set it up in my skills directory. Then
   show me how to use the skill.
   ```
4. Ask the agent to connect your model.

These recordings show [Codex][codex] and [URSA][ursa] connecting
[`mist-models/mist-mixtures-zffffbex`](https://huggingface.co/mist-models/mist-mixtures-zffffbex)
to Nomad, starting from clean checkouts of [MIST](https://github.com/BattModels/mist)
and finishing with validated MCP tools.

::::{tab-set}
:::{tab-item} Codex

```{asciinema-player} codex-mist.cast
:cols: 100
:rows: 24
:speed: 13.476
:idle-time-limit: 1
:poster: npt:0:03
:theme: asciinema
:autoplay:
:loop:
```
:::

:::{tab-item} URSA
```{asciinema-player} ursa-mist.cast
:cols: 100
:rows: 30
:speed: 1.9
:idle-time-limit: 1
:poster: npt:0:03
:theme: asciinema
:autoplay:
:loop:
```
:::
::::

:::::

## What you are building

Nomad serves tools from configuration rather than from an ad hoc Python entry
point. In practice, connecting a SciFM means supplying four pieces:

- Importable Python code for the tool class or function in a
  [pip-installable](https://packaging.python.org/en/latest/overview/) package.
- A reachable model directory for the weights and configuration (`name_or_path`).
- A model card based on {repo_file}`container/model-card.md <container/model-card.md>`.
- A config entry (`fmod_models` or `tools`) in {repo_file}`nomad.yml <container/demo/nomad.yml>`.

This page focuses on getting that integration working end to end. Specific
deployment rules and packaging constraints live in the
{doc}`Deployment Specification </deployments/deployment-spec>`.

```{important}
This guide uses [uv][] for package management.
[uv][] is not required to deploy a model with Nomad.
```

## Create an Importable Package

`nomad serve` loads your class or function by dotted import path in the model's
own Python environment, which Nomad builds from the model's
{py:attr}`~nomad.config.TorchModuleConfig.env`. As such the adapter-code must
live in a python package that is
[pip-installable](https://packaging.python.org/en/latest/tutorials/packaging-projects/#packaging-python-projects)

A Minimal repository shape is:

```text
my_pkg/
  pyproject.toml
  src/my_pkg/mcp.py
```

```{tip}
You can create this quickly with `uv init --package ./my_pkg`.
Replace `./my_pkg` with your desired package name.
```

To quickly check if your package is importable, from the top-level `./my_pkg`
directory, run:

```bash
uv run python -I -c "from my_pkg.mcp import MyModelTool; print(MyModelTool)"
```


## Writing a `TorchModuleTool`

A {py:class}`nomad.fm_base_tool.TorchModuleTool` is the adapter between
Nomad's MCP-facing tool interface and your underlying PyTorch model. In
practice, you are not exposing your raw training interface. You are defining an
agent-friendly scientific query and then wiring that query into the model.

Before you write code, answer three questions:

- What is the scientific query you want the tool to answer?
- What should one tool call take as input?
- What should one tool call return?

For agent workflows, prefer JSON-friendly inputs and outputs over raw tensors
or large binary payloads. A good pattern is to make one tool call represent one
scientific query and return one structured answer. That keeps the interface
easy for an agent to supply, inspect, and reuse.

For rollout, PDE, or grid-based models, start by looking at
{repo_file}`src/nomad/well_format.py <src/nomad/well_format.py>`. In
particular, {py:class}`nomad.well_format.AutoRegressiveInput` and
{py:class}`nomad.well_format.WellFormat` provide a ready-made contract for
stateful scientific model inputs and outputs. PDE tools should also document
the model `dt` in their tool description, prefer `t_start=0.0`, and ensure
`t_final >= duration` when using rollout-style inputs.

### The four methods you usually implement

Most model integrations only need to define:

- {py:meth}`TorchModuleTool.from_pretrained <nomad.fm_base_tool.TorchModuleTool.from_pretrained>`:
  load the model and any supporting artifacts such as tokenizers, then return a
  configured tool instance.
- {py:meth}`TorchModuleTool.preprocess <nomad.fm_base_tool.TorchModuleTool.preprocess>`:
  convert a batch of typed tool inputs into the batched structure your model
  actually expects.
- {py:meth}`TorchModuleTool._forward <nomad.fm_base_tool.TorchModuleTool._forward>`:
  optionally override the default forward path when you need custom model
  invocation or need to preserve metadata through inference.
- {py:meth}`TorchModuleTool.postprocess <nomad.fm_base_tool.TorchModuleTool.postprocess>`:
  convert batched model outputs back into one typed result per input item.


### Minimal skeleton

```python
from collections.abc import Sequence

import torch
from pydantic import BaseModel, Field

from nomad.fm_base_tool import TorchModuleTool

# # For PDE Models
# from nomad.well_format import AutoRegressiveInput, WellFormat

# # For SciFMs that need tensor inputs or outputs
# from nomad.well_format import Tensor


class MyModelInput(BaseModel):
    molecule: str = Field(description="Input query for one prediction")


class MyModelOutput(BaseModel):
    score: float = Field(description="Predicted value for the input query")


class MyModelTool(
    TorchModuleTool[
        MyModelInput,
        MyModelOutput,
        dict[str, torch.Tensor],
        torch.Tensor,
    ]
):
    args_schema: type[MyModelInput] = MyModelInput
    output_schema: type[MyModelOutput] = MyModelOutput

    @classmethod
    def from_pretrained(cls, name_or_path: str, **kwargs):
        model = load_model_somehow(name_or_path, **kwargs)
        return cls(
            name="my-model",
            description="Predicts a score for one molecule.",
            fm=model,
            batch_size=32,
            device=model.device,
        )

    def preprocess(self, inputs: Sequence[MyModelInput]) -> dict[str, torch.Tensor]:
        encoded = encode_batch([item.molecule for item in inputs])
        return {key: value.to(self.device) for key, value in encoded.items()}

    def postprocess(self, model_output: torch.Tensor):
        for row in model_output:
            yield MyModelOutput(score=float(row.item()))
```

### Implementation notes

- Define {py:attr}`~nomad.fm_base_tool.TorchModuleTool.args_schema` and
  {py:attr}`~nomad.fm_base_tool.TorchModuleTool.output_schema` as
  {py:class}`Pydantic models <pydantic.BaseModel>`that describe the
  MCP tool interface, not your raw model tensors.
- Put heavyweight loading logic in
  {py:meth}`TorchModuleTool.from_pretrained <nomad.fm_base_tool.TorchModuleTool.from_pretrained>`,
  not `__init__`.
- In {py:meth}`TorchModuleTool.preprocess <nomad.fm_base_tool.TorchModuleTool.preprocess>`,
  assume you are receiving a batch. Even if each call looks scalar at the CLI
  or in MCP Inspector, Nomad may batch several requests together.
- Move tensors to `self.device` in
  {py:meth}`TorchModuleTool.preprocess <nomad.fm_base_tool.TorchModuleTool.preprocess>`.
  `TorchModuleTool` execution should use only that device. Multi-GPU models are not supported.
- In {py:meth}`TorchModuleTool.postprocess <nomad.fm_base_tool.TorchModuleTool.postprocess>`,
  yield one output object at a time rather than returning the whole batch as one
  result.
- Use the tool description and field descriptions carefully. Agents and human
  operators both rely on that text to decide when and how to call the tool.
  Keep descriptions concise and put detailed model information in the model
  card.
- If your model produces very large outputs, rethink the tool interface before
  exposing it directly. Large payloads are awkward for both MCP clients and
  language-model-driven agents.
- Do not write to stdout from model or tool code. Use Python logging instead.
- Tools should not write persistent files. If a temporary file is unavoidable,
  create it per invocation with the {py:mod}`tempfile` module.

```{caution}
Overriding `__init__` is *highly discouraged* because
{py:class}`~nomad.fm_base_tool.TorchModuleTool` is a
{py:class}`pydantic.BaseModel`. Custom `__init__` behavior is possible, but
[considerably more complex](https://pydantic.dev/docs/validation/latest/concepts/models/#defining-a-custom-__init__)
than loading the model in
{py:meth}`TorchModuleTool.from_pretrained <nomad.fm_base_tool.TorchModuleTool.from_pretrained>`.
```

### Example adapters

The {repo_file}`demo server <container/demo>` shows how two
{py:class}`~nomad.fm_base_tool.TorchModuleTool` adapters handle different input
formats and batch predictions. Both are configured in
{repo_file}`nomad.yml <container/demo/nomad.yml>`.

- {repo_file}`diffunet2.py <container/demo/src/nomad_demo/diffunet2.py>`
  serves [JANUS](https://huggingface.co/90879c/Janus-first2last), a PDE
  surrogate for the [HEAT PLI dataset](https://arxiv.org/abs/2604.18828).
- {repo_file}`mist.py <container/demo/src/nomad_demo/mist.py>` serves
  [MIST](https://huggingface.co/mist-models), a foundation model for
  [predicting molecular properties](https://arxiv.org/abs/2510.18900).

### Choosing `fmod_models` vs `tools`

- Use `fmod_models` when your class is a
  {py:class}`nomad.fm_base_tool.TorchModuleTool`.
- Use `tools` for regular callables, such as CPU-only Python functions.

If you are serving one SciFM, start with a complete `nomad.yml` like this:

```yaml
fmod_models:
  - model_class: my_pkg.mcp.MyModelTool
    name_or_path: my-org/my-model-v2
    env: my-pkg==1.2
    tool_name: my-model-v2
    batch_size: 32
```

Add entries under `tools` only when you also want regular Python callables
registered alongside the model.

## Creating an Input and Output Schema

The input and output schemas of your
{py:class}`~nomad.fm_base_tool.TorchModuleTool` define how agents interact with
your model. Designing this interface is key; the rest of the
{py:class}`~nomad.fm_base_tool.TorchModuleTool` implementation is plumbing.
Keep these guidelines in mind:

1. Prefer inputs that map directly to a single model invocation.
2. Consider multiple tools instead of one more complex tool. Nomad handles
   de-duplicating model weights, so the runtime penalty for more tools is
   minimal.
3. Prefer built-in formats where possible, but build an interface that works
   for your model first.

| Model Interface | Suggested Schema |
|:---:|:---|
| Single fixed-shape array | {py:func}`nomad.well_format.TensorField` with a {py:class}`pydantic.AfterValidator` |
| Arbitrary tensor | {py:data}`nomad.well_format.Tensor` |
| Coordinates, BCs and named physical fields | {py:class}`~nomad.well_format.WellFormat` |
| Stateful evolution or rollout | {py:class}`~nomad.well_format.WellFormat` and {py:class}`~nomad.well_format.AutoRegressiveInput` |
| Small scalar or list data | Ordinary JSON-friendly {py:class}`pydantic.BaseModel` fields |

### Enforcing Exact Tensor Shapes

To enforce an exact shape, add an {py:class}`~pydantic.AfterValidator`:

```python
from typing import Annotated

import torch
from pydantic import AfterValidator

from nomad.well_format import TensorField


def require_image_shape(value: torch.Tensor) -> torch.Tensor:
    if value.shape != (3, 224, 224):
        raise ValueError("Expected shape (3, 224, 224)")
    return value


ImageTensor = Annotated[
    TensorField(min_rank=3, shape_str="channels height width"),
    AfterValidator(require_image_shape),
]
```

## Hosting Your Model Weights

The weights and configuration for your model must be stored in a
[Hugging Face-style model directory](https://huggingface.co/docs/hub/models).
Prefer hosting that directory as an external model source. The path to this
directory is passed to
{py:meth}`TorchModuleTool.from_pretrained <nomad.fm_base_tool.TorchModuleTool.from_pretrained>`
to load your model. This directory is referenced by the `name_or_path` field
for the model under `fmod_models` in the config.

`TorchModuleTool.from_pretrained(name_or_path)` should accept the resolved
`name_or_path` without requiring extra keyword arguments and should return a
fresh, independent tool instance each time it is called. The tool manager may
call it repeatedly while serving a model; see {doc}`../reference/api-tool-manager`
for lifecycle details.

Recommended `name_or_path` values:

| Source | Example |
| --- | --- |
| [Hugging Face](https://huggingface.co/docs/hub/models) | `hf://my-org/my-model-v2` |
| [ORAS artifact](https://oras.land/docs/) | `oras://registry.example.org/my-org/my-model:v1#models/my-model-v1` |
| [Git/Git LFS](https://git-lfs.com/) | `git+ssh://git@example.org/my-org/models.git@main#models/my-model-v1` |

```{tip}
For more `name_or_path` formats, see the {ref}`model source table <model-source-formats>`.
```

If you use a local model directory for development, choose a directory name
that satisfies [SEP-986][] tool naming constraints.
use a distinct directory name for each weight revision, and include a model
card matching the {repo_file}`template <container/model-card.md>`.

### Upload Weights to Hugging Face

Use Hugging Face when you want to publish the model directory as a Hub model
repository. Follow Hugging Face's
[uploading models guide](https://huggingface.co/docs/hub/en/models-uploading#uploading-models)
to create the repository and upload the files.

Once the model is uploaded, reference it with an `hf://org/name` URI:

```text
name_or_path: hf://my-org/my-model-v2
```

If the model files are inside a subdirectory of the repository, add that
subdirectory as a fragment:

```text
name_or_path: hf://my-org/my-model-v2#models/my-model-v2
```

### Push Weights to ORAS

Use [ORAS](https://oras.land/) when you want model weights in an
OCI-compatible registry, separate from your source repository. Start with a
[Hugging Face-style model directory](https://huggingface.co/docs/hub/models):

```text
models/my-model-v1/
  config.json
  model.safetensors
  tokenizer.json
```

[Install ORAS](https://oras.land/docs/installation/), log in to your registry,
then push the model directory from the project root:

```bash
oras login registry.example.org
oras push \
  registry.example.org/my-org/my-model:v1 \
  models/my-model-v1/
```

Reference the pushed artifact in `nomad.yml` with the model directory as a
subpath:

```text
name_or_path: oras://registry.example.org/my-org/my-model:v1#models/my-model-v1
```

For reproducible deployments, resolve the tag to a digest and use the pinned
URI:

```bash
oras resolve registry.example.org/my-org/my-model:v1
```

```text
name_or_path: oras://registry.example.org/my-org/my-model@sha256:...#models/my-model-v1
```

If the registry is private, make sure the environment that runs Nomad can
authenticate to it before startup.

### Store Weights with Git LFS

Weights hosted within your project's repository MUST be stored with
[Git LFS](https://git-lfs.com/). Install Git LFS before continuing.
The model directory should still match the
[Hugging Face model repository format](https://huggingface.co/docs/hub/models).
Then, within your project's repository:

```shell
git lfs install
git lfs track '*.safetensors' '*.pth' # Plus any other large files used by your model
git add .gitattributes
git add path/to/model_directory
git commit -m "Adding model"
git push
```


## Serving with Nomad

Create a {doc}`server configuration </reference/api-config>` named `nomad.yml` with an entry for your adapter.

```yaml

fmod_models:
  - model_class: my_pkg.mcp.MyModelTool
    name_or_path: my-org/my-model
    env: my-pkg>=1.2
    tool_name: my-model
    batch_size: 16
# - model_class: my_pkg.mcp.MyModelTool
#   [...]
#   Additional model can be defined iff desired
```

| Item | Description |
|:--- |:--------------|
| `model_class` | Import path for the adapter |
| `name_or_path` | {ref}`Model Source Spec <model-source-formats>` for the adapter weights |
| `env` (Optional) | A [PEP 508](https://peps.python.org/pep-0508/) install specification for the adapter package |
| `tool_name` (Optional) | The MCP tool name, overrides the default name |
| `batch_size` (Optional) | Sets the maximum batch size Nomad will send to the adapter |

```{warning}
For local development, a direct reference (i.e. `my-pkg @ file:///absolute/path/to/my_pkg`) is supported.
However, a PyPI or Git based reference is *highly recommended* for deployments.
```

```{seealso}
See {py:class}`~nomad.config.TorchModuleConfig` for further detail about configuring an adapter.
```

For clients that connect over HTTP, start the {mcp}`HTTP MCP server <specification/latest/basic/transports>` with
{ref}`nomad serve <cli-nomad-serve>`:

```bash
nomad serve --transport http path/to/nomad.yml
```

Expected output (truncated):

```text
INFO:     Application startup complete.
INFO:     Uvicorn running on http://localhost:8000
```

🎉 Congrats, your model is now being served via Nomad! Be sure to
[validate](#validate) your adapter to make sure everything is functioning
correctly.

:::{dropdown} MNIST example

From the Nomad repository root, start the {repo_file}`MNIST Adapter <docs/examples/mnist/adapter.py>` with:

```shell
uv run --directory docs/examples \
  nomad serve --transport http mnist/nomad.yml
```

:::


## Validate

Once created, the adapter should be checked for correctness. This can be done
via {doc}`automated testing <testing>`, by manually exercising the adapter
through {mcp}`MCP <specification/2025-11-25/server/tools#calling-tools>` or via
{doc}`Programmatic Tool Calling </reference/api-gateway>`. Adapters can be
tested in multiple ways, with differing limitations:

| Method | Useful For | Limitations |
| :----- | :--------: | :---------: |
| {py:class}`~nomad.testing.TorchModuleToolTests` | Automated Testing | Non-Interactive |
| [MCP Inspector][] | Quick Manual Inspection | Input/Outputs must be simple types (e.g. no {py:data}`~nomad.well_format.Tensor`) |
| [FastMCP client](https://gofastmcp.com/docs/clients/tools) Script | Bulk Querying, Complex Types (e.g. {py:data}`~nomad.well_format.Tensor`) | Requires a separate Nomad Server |
| [`nomad cmx`](#via-nomad-code-mode-exec) | Bulk Querying, Complex Types (e.g. {py:data}`~nomad.well_format.Tensor`) | Higher Per-Query Overhead |

Generally, testing with {py:class}`~nomad.testing.TorchModuleToolTests` can
help validate the behavior of the adapter. While, programmatic
([FastMCP](#via-a-fastmcp-script) or [`nomad cmx`](#via-nomad-code-mode-exec))
or manual ([MCP Inspector](#via-mcp-inspector)) can help validate the actual
outputs from the model.

### Testing with pytest

See {doc}`Testing Adapters <testing>` for examples of validating an adapter with {py:class}`~nomad.testing.TorchModuleToolTests`.

An exemplar {repo_file}`TorchModuleToolTests <docs/examples/mnist/test_mnist_adapter.py>`
for an {repo_file}`MNIST classifier <docs/examples/mnist/model.py>` has been
[provided](testing.md#a-test-suite-for-an-mnist-adapter).



### Via MCP Inspector

You can call your model from a browser with [MCP Inspector][]. Run the following
from your project directory so Inspector can start Nomad and connect over stdio.

```shell
npx @modelcontextprotocol/inspector -- \
    uv run nomad serve --transport stdio nomad.yml
```

Open the URL Inspector prints and connect to the server. Under **Tools**, select
`my_model`, enter `O[C@H]1[C@H](C(C)C)CC[C@@H](C)C1` in the `molecule` field,
and run the tool. You should see the `score` from `MyModelOutput` in the result.

:::{dropdown} MNIST example

From the Nomad repository root, enter the example directory and launch Inspector with the
{repo_file}`MNIST server configuration <docs/examples/mnist/nomad.yml>`.

```shell
cd docs/examples
npx @modelcontextprotocol/inspector -- \
    uv run nomad serve --transport stdio mnist/nomad.yml
```

Select `classify_digit` under **Tools**. For the `image` field, we need a
serialized tensor. Open a second terminal at the repository root and run the
following to get a 28 × 28 image with a line down the diagonal.

```shell
cd docs/examples
uv run python - <<'PY'
import torch
from mnist.adapter import DigitInput

print(DigitInput(image=torch.eye(28)).model_dump(mode="json")["image"])
PY
```

Paste the printed string into `image` and run the tool. The result contains a
`digit` from 0 through 9 and ten `logits`.

```{hint}
Using the MCP Inspector to validate adapters that use {py:class}`~nomad.well_format.Tensor` inputs/ouputs is not recommended.

```
:::

### Via Nomad Code-Mode-Exec

{ref}`nomad cmx <cli-nomad-code-mode-exec>` runs a Python script within the
{doc}`code-mode gateway </reference/api-gateway>`. With `--nomad-config`, CMX
starts a local Nomad server, makes its tools available under `mcp_tools.nomad`,
and stops the server when the script finishes.

Create `gateway.yml` to launch the [server configured above](#configure-the-nomad-server).
Here, `nomad` is the name the gateway uses for that server.

```yaml
servers:
  nomad:
    transport: stdio
    command: nomad
    args:
      - serve
      - path/to/nomad.yml
```

Save the following as `cmx_adapter.py`. The configured tool name `my-model` is
{py:func}`normalized <nomad.common.name_sanitize.sanitize_python_name>` to the
Python name `my_model`.

```python
from mcp_tools import nomad
from my_pkg.mcp import MyModelOutput

# Display the methods defined by the server.
print(nomad.__dict__)

# We can then call `my_model` by passing the inputs
# indicated by MyModelInput, getting back a plain dict
# representation of MyModelOutput
out_dict = nomad.my_model(molecule="O[C@H]1[C@H](C(C)C)CC[C@@H](C)C1")
print(type(out_dict), out_dict)

# MyModelOutput can be reconstructed using model_validate
# from the plain dict
out = MyModelOutput.model_validate(out_dict)
print(type(out), out)
```

This script can be executed like:

```shell
nomad code-mode-exec --config gateway.yml cmx_adapter.py
```

:::{dropdown} MNIST example

To call the {repo_file}`MNIST adapter <docs/examples/mnist/adapter.py>`, we pass
a 28 × 28 tensor directly to `classify_digit` as its `image` argument. We can
then reconstruct a `Digit` from the returned dict and print out it's prediction:

```{literalinclude} ../examples/mnist/classify_digit_cmx.py
:language: python
```

From the Nomad repository root, run the
{repo_file}`CMX script <docs/examples/mnist/classify_digit_cmx.py>` in the example
directory with the {repo_file}`MNIST server configuration <docs/examples/mnist/nomad.yml>`.

```shell
uv run --directory docs/examples \
    nomad cmx --nomad-config mnist/nomad.yml mnist/classify_digit_cmx.py
```

:::

### Via a FastMCP Script

Save the following as `fastmcp_adapter.py`. Here we use a
[FastMCP client](https://gofastmcp.com/docs/clients/tools) to call `my_model`
with the same molecule as the CMX example. The
[stdio transport](https://gofastmcp.com/docs/clients/transports#stdio-transport)
starts Nomad using `nomad.yml`. We can then reconstruct `MyModelOutput` from
`response.structured_content`.

```python
import asyncio
import sys

from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from my_pkg.mcp import MyModelOutput


async def main():
    transport = StdioTransport(
        command=sys.executable,
        args=["-m", "nomad", "serve", "--transport", "stdio", "nomad.yml"],
        keep_alive=False,
    )
    async with Client(transport) as client:
        response = await client.call_tool(
            "my_model", {"molecule": "O[C@H]1[C@H](C(C)C)CC[C@@H](C)C1"}
        )
    out = MyModelOutput.model_validate(response.structured_content)
    print(out.model_dump_json())


if __name__ == "__main__":
    asyncio.run(main())
```

Run the script from the directory containing [`nomad.yml`](#configure-the-nomad-server).
The client stops Nomad at the end of the `async with` block.

```shell
uv run python fastmcp_adapter.py
```

For an [already-running HTTP server](#configure-the-nomad-server), use
`Client("http://127.0.0.1:8000/mcp")` in the same script.

:::{dropdown} MNIST example

Here we call `classify_digit` with the same image as the MNIST CMX example.
`Digit.model_validate(response.structured_content)` gives us the prediction as a
`Digit`. Inside the `async with` block, you can also use `await client.list_tools()`
to see the tool names and schemas, or call `classify_digit` again with another image.

```{literalinclude} ../examples/mnist/classify_digit_fastmcp.py
:language: python
```

From the repository root, run the
{repo_file}`FastMCP script <docs/examples/mnist/classify_digit_fastmcp.py>`
as a Python module. It launches Nomad with `mnist/nomad.yml`.

```shell
uv run --directory docs/examples python -m mnist.classify_digit_fastmcp
```

The client prints a JSON object with `digit` and `logits`. With the same
checkpoint, these fields match the CMX `result`.
:::


[SEP-986]: https://modelcontextprotocol.io/seps/986-specify-format-for-tool-names
[uv]: https://docs.astral.sh/uv/
[MCP Inspector]: https://modelcontextprotocol.io/docs/tools/inspector
[codex]: https://chatgpt.com/codex/
[claude-code]: https://code.claude.com/docs/en/overview
[ursa]: https://lanl.github.io/ursa/
