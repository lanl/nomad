from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Self, TypedDict

import torch
from pydantic import BaseModel, Field
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerBase

from nomad.fm_base_tool import TorchModuleTool

from .smiles import (
    SMILES,
    MolecularProperties,
    Property,
    validate_and_canonicalize_smiles,
)


class Molecule(BaseModel):
    smi: SMILES = Field(description="SMILES string for one molecule")


class MistInputs(TypedDict):
    molecules: list[Molecule]
    input_ids: torch.Tensor
    attention_mask: torch.Tensor


class MistOutput(TypedDict):
    molecules: list[Molecule]
    output: torch.Tensor


class FinetunedMistModel(
    TorchModuleTool[Molecule, MolecularProperties, MistInputs, MistOutput]
):
    """Small adapter for finetuned public MIST sequence models."""

    tokenizer: PreTrainedTokenizerBase
    channels: list[str]
    channel_definitions: list[dict[str, Any]]
    encoding: str = "smiles"
    args_schema: type[Molecule] = Molecule
    output_schema: type[MolecularProperties] = MolecularProperties

    @classmethod
    def from_pretrained(
        cls,
        name_or_path: str | Path,
        *args,
        batch_size: int = 16,
        channels: list[str] | None = None,
        **kwargs,
    ) -> Self:
        kwargs.setdefault("trust_remote_code", True)
        model = AutoModel.from_pretrained(name_or_path, *args, **kwargs)
        tokenizer = AutoTokenizer.from_pretrained(name_or_path, **kwargs)
        path = Path(name_or_path)
        name = path.name.replace(".", "p") if path.exists() else str(name_or_path)
        encoding = getattr(model.config, "encoding", "smiles")
        channel_definitions = _channel_definitions(model)
        selected_channels = channels or [item["name"] for item in channel_definitions]
        return cls(
            name=name,
            description=f"Predicts {', '.join(selected_channels)} for one SMILES string.",
            fm=model.eval(),
            tokenizer=tokenizer,
            channels=selected_channels,
            channel_definitions=channel_definitions,
            encoding=encoding,
            batch_size=batch_size,
        )

    def preprocess(self, inputs: Sequence[Molecule]) -> MistInputs:
        smis = [item.smi for item in inputs]
        if self.encoding != "smiles":
            smis = [
                validate_and_canonicalize_smiles(smi, self.encoding) for smi in smis
            ]

        encoded = self.tokenizer(
            smis, padding=True, return_attention_mask=True, return_tensors="pt"
        )
        return {
            "molecules": list(inputs),
            "input_ids": encoded["input_ids"].to(self.device),
            "attention_mask": encoded["attention_mask"].to(self.device),
        }

    def _forward(self, model_inputs: MistInputs) -> MistOutput:
        outputs = self.fm(
            input_ids=model_inputs["input_ids"],
            attention_mask=model_inputs["attention_mask"],
        )
        return {
            "molecules": model_inputs["molecules"],
            "output": _as_tensor(outputs).detach().cpu(),
        }

    def postprocess(self, model_output: MistOutput) -> Iterable[MolecularProperties]:
        molecules = model_output["molecules"]
        values = model_output["output"]
        if values.ndim == 1:
            values = values.unsqueeze(-1)
        expected_shape = (len(molecules), len(self.channel_definitions))
        if values.shape != expected_shape:
            raise ValueError(
                f"Expected MIST predictions shaped {expected_shape} (molecules, channels), "
                f"got {tuple(values.shape)}"
            )
        for row, molecule in zip(values.tolist(), molecules, strict=True):
            properties = {
                channel["name"]: Property(
                    value=value,
                    units=channel.get("units", channel.get("unit")),
                    description=channel.get("description"),
                )
                for channel, value in zip(self.channel_definitions, row, strict=True)
                if channel["name"] in self.channels
            }
            yield MolecularProperties(molecule=molecule.smi, properties=properties)


def _channel_definitions(model: torch.nn.Module) -> list[dict[str, Any]]:
    channels = getattr(model, "channels", None) or getattr(
        getattr(model, "config", None),
        "channels",
        None,
    )
    if channels:
        return [
            channel if isinstance(channel, dict) else {"name": str(channel)}
            for channel in channels
        ]
    num_labels = getattr(getattr(model, "config", None), "num_labels", 1)
    names = (
        ["prediction"]
        if num_labels == 1
        else [f"prediction_{index}" for index in range(num_labels)]
    )
    return [{"name": name} for name in names]


def _as_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, (tuple, list)):
        for value in output:
            if isinstance(value, torch.Tensor):
                return value
    raise TypeError(f"MIST model returned unsupported output type: {type(output)!r}")
