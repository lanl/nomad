"""Exercise the demo adapters with small local, deterministic model checkpoints."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("nomad_demo", reason="Run with the container/demo environment")

from nomad_demo import diffunet2, mist
from nomad_demo.ddpm import DDPMPredictor
from nomad_demo.smiles import MolecularProperties, Property
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from nomad.testing import TorchModuleToolTests
from nomad.well_format import AutoRegressiveInput, Domain, WellFormat


class TinyRegressor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding.from_pretrained(
            torch.tensor([[0.0], [0.0], [1.0], [2.0], [3.0]])
        )
        self.config = SimpleNamespace(encoding="smiles", channels=[{"name": "score"}])

    def forward(self, input_ids, attention_mask, **kwargs):
        logits = (self.embedding(input_ids) * attention_mask.unsqueeze(-1)).sum(1)
        return SimpleNamespace(logits=logits)


class TestFinetunedMistModel(TorchModuleToolTests):
    tool_class = mist.FinetunedMistModel
    max_batch_size = 5

    @pytest.fixture
    def model_directory(self, tmp_path, monkeypatch) -> Path:
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(
                WordLevel(
                    {"[PAD]": 0, "[UNK]": 1, "C": 2, "CC": 3, "O": 4},
                    unk_token="[UNK]",
                )
            ),
            pad_token="[PAD]",
            unk_token="[UNK]",
        )
        tokenizer.save_pretrained(tmp_path)
        torch.save(TinyRegressor().state_dict(), tmp_path / "weights.pt")

        def load_model(path, **kwargs):
            model = TinyRegressor()
            model.load_state_dict(
                torch.load(Path(path) / "weights.pt", weights_only=True)
            )
            return model.eval()

        monkeypatch.setattr(mist.AutoModel, "from_pretrained", load_model)
        return tmp_path

    @pytest.fixture
    def inputs(self) -> list[mist.Molecule]:
        return [mist.Molecule(smi=smi) for smi in ("C", "CC", "O")]

    @pytest.fixture
    def outputs(self) -> list[MolecularProperties]:
        return [
            MolecularProperties(
                molecule=smi,
                properties={
                    "score": Property(value=value, units=None, description=None)
                },
            )
            for smi, value in (("C", 1.0), ("CC", 2.0), ("O", 3.0))
        ]


class TinyDiffusion(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("increment", torch.tensor(1.0))

    def predict(self, density, **kwargs):
        return density + self.increment.item()


class TestDiffUnet2(TorchModuleToolTests):
    tool_class = diffunet2.DiffUnet2
    max_batch_size = 3
    fm_forward_method = "predict_batch"
    forward_modes = ["real", "mock"]

    def fm_forward(self, forward, densities, **kwargs):
        return [density + 1 for density in densities]

    @pytest.fixture
    def model_directory(self, tmp_path, monkeypatch) -> Path:
        torch.save(TinyDiffusion().state_dict(), tmp_path / "weights.pt")

        def load_model(path):
            model = TinyDiffusion()
            model.load_state_dict(
                torch.load(Path(path) / "weights.pt", weights_only=True)
            )
            return DDPMPredictor(model)

        monkeypatch.setattr(DDPMPredictor, "from_pretrained", load_model)
        return tmp_path

    @pytest.fixture
    def inputs(self) -> list[AutoRegressiveInput]:
        return [
            AutoRegressiveInput(
                duration=duration,
                initial_state=WellFormat(
                    dataset_name="tiny-diffusion",
                    grid_type="cartesian",
                    n_spatial_dims=2,
                    dimensions=Domain(spatial_dims=["x", "y"], time=[0.0]),
                    t0_fields={"av_density": torch.full((1, 2, 3), density)},
                ),
            )
            for duration, density in ((1.0, 0.0), (2.0, 2.0))
        ]

    @pytest.fixture
    def outputs(self) -> list[WellFormat]:
        return [
            WellFormat(
                dataset_name="tiny-diffusion",
                grid_type="cartesian",
                n_spatial_dims=2,
                dimensions=Domain(spatial_dims=["x", "y"], time=[0.0, duration]),
                t0_fields={
                    "av_density": torch.stack(
                        [torch.full((2, 3), density), torch.full((2, 3), density + 1)]
                    )
                },
            )
            for duration, density in ((1.0, 0.0), (2.0, 2.0))
        ]
