"""A small offline adapter for executable documentation examples."""

from pathlib import Path

import torch
from pydantic import BaseModel

from nomad.fm_base_tool import TorchModuleTool


class MyModelInput(BaseModel):
    molecule: str


class MyModelOutput(BaseModel):
    score: float


class ScoreModel(torch.nn.Module):
    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.embedding = torch.nn.Embedding.from_pretrained(
            torch.tensor([[0.0], [0.25], [0.75]]) * scale
        )

    def forward(self, model_inputs):
        return self.embedding(model_inputs["input_ids"]).sum(dim=1)


class MyModelTool(
    TorchModuleTool[MyModelInput, MyModelOutput, dict[str, torch.Tensor], torch.Tensor]
):
    args_schema: type[MyModelInput] = MyModelInput
    output_schema: type[MyModelOutput] = MyModelOutput
    description: str = "Return toy scores for the documentation examples."

    @classmethod
    def from_pretrained(cls, name_or_path: str, **kwargs):
        model = ScoreModel()
        model.load_state_dict(
            torch.load(
                Path(name_or_path) / "weights.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        return cls(fm=model.eval(), **kwargs)

    def preprocess(self, inputs):
        vocabulary = {"C": 1, "CC": 2}
        return {
            "input_ids": torch.tensor(
                [[vocabulary[item.molecule]] for item in inputs], device=self.device
            )
        }

    def postprocess(self, model_output):
        return [MyModelOutput(score=float(row.item())) for row in model_output]
