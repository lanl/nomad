import json
from pathlib import Path

import torch
from pydantic import BaseModel, ConfigDict, Field

from nomad.fm_base_tool import TorchModuleTool
from nomad.well_format import Tensor


class DigitInput(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    image: Tensor
    """ 28x28 Grayscale image of the digit to be classified """


class Digit(BaseModel):
    digit: int = Field(ge=0, le=9)
    """ The predicted digit """

    logits: list[float]
    """ Logits for all digits """


class ClassifyDigitAdapter(
    TorchModuleTool[DigitInput, Digit, torch.Tensor, torch.Tensor]
):
    # Here we instantiate a ClassifyDigit model from a saved model directory
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
        from .model import ClassifyDigit

        model_directory = Path(pretrained_model_name_or_path)
        with open(model_directory / "config.json") as fid:
            config = json.load(fid)

        fm = ClassifyDigit(config["n_cnn"], config["n_dense"])
        state = torch.load(model_directory / "weights.pt", map_location="cpu")
        fm.load_state_dict(state)

        return cls(
            fm=fm.eval(),
            name="classify_digit",
            description="Classify the digit shown in a 28x28 gray scale image",
            args_schema=DigitInput,
            output_schema=Digit,
            **kwargs,
        )

    # Here we pack a batch of DigitInputs into a single input to ClassifyDigit
    def preprocess(self, inputs: list[DigitInput]):
        batch = []
        for input in inputs:
            assert input.image.shape == (28, 28)
            batch.append(input.image.unsqueeze(0))
        return torch.stack(batch).to(device=self.device, dtype=torch.float32)

    # Here we unpack the output of ClassifyDigit (B, C) into individual Digit predictions
    def postprocess(self, model_output: torch.Tensor):
        digits = model_output.argmax(dim=-1).to("cpu")
        for bdx in range(model_output.shape[0]):
            yield Digit(digit=digits[bdx].item(), logits=model_output[bdx].tolist())
