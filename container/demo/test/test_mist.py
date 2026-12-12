"""Exercise the MIST adapter with a small local checkpoint and tokenizer."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from nomad_demo import mist
from nomad_demo.smiles import MolecularProperties, Property
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from nomad.testing import TorchModuleToolTests


class TinyRegressor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding.from_pretrained(
            torch.tensor([[0.0], [0.0], [1.0], [2.0], [3.0]])
        )
        self.config = SimpleNamespace(
            encoding="smiles", channels=[{"name": "score", "unit": "dimensionless"}]
        )

    def forward(self, input_ids, attention_mask):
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
    def queries(self) -> tuple[list[mist.Molecule], list[MolecularProperties]]:
        examples = [("C", 1.0), ("CC", 2.0), ("O", 3.0)]
        inputs = [mist.Molecule(smi=smi) for smi, _ in examples]
        outputs = [
            MolecularProperties(
                molecule=smi,
                properties={
                    "score": Property(
                        value=value, units="dimensionless", description=None
                    )
                },
            )
            for smi, value in examples
        ]
        return inputs, outputs

    def assert_output(self, input, output, expected_output=None):
        if expected_output is not None:
            assert output == expected_output

    def test_reuse_preprocessed_batch(self, tool, queries):
        inputs, outputs = queries
        batch = tool.preprocess(inputs)
        for _ in range(2):
            assert list(tool.postprocess(tool._forward(batch))) == outputs

    @pytest.mark.parametrize("shape", [(1, 1), (2, 2)])
    def test_mismatched_predictions(self, tool, queries, mock_fm, shape):
        inputs, _ = queries
        mock_fm.return_value = torch.zeros(shape)
        with pytest.raises(ValueError, match="molecules, channels"):
            tool.batch(inputs[:2])
