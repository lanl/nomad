"""Small CPU tool for the offline image test."""

from pathlib import Path

import idna
import torch
from pydantic import BaseModel

from nomad.fm_base_tool import TorchModuleTool


class Input(BaseModel):
    value: int


class Output(BaseModel):
    value: int
    version: str
    torch_file: str


class Tool(TorchModuleTool):
    name: str | None = "offset"
    description: str = "Add an offset loaded from the packaged weights."
    args_schema: type[Input] = Input
    output_schema: type[Output] = Output
    batch_size: int = 1
    offset: int

    @classmethod
    def from_pretrained(cls, source):
        return cls(
            fm=torch.nn.Identity(), offset=int((Path(source) / "weight").read_text())
        )

    def preprocess(self, inputs):
        return inputs

    def _forward(self, inputs):
        return inputs

    def postprocess(self, inputs):
        for item in inputs:
            yield Output(
                value=item.value + self.offset,
                version=idna.__version__,
                torch_file=str(Path(torch.__file__).resolve()),
            )
