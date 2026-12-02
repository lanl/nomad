"""Run the MIST adapter against a pinned Hugging Face checkpoint."""

import math
from pathlib import Path

import pytest
from nomad_demo.mist import FinetunedMistModel, Molecule

from nomad.hub import RepoSpec
from nomad.testing import TorchModuleToolTests


class TestHostedMistModel(TorchModuleToolTests):
    tool_class = FinetunedMistModel

    @pytest.fixture(scope="session")
    @classmethod
    def model_directory(cls) -> Path:
        return RepoSpec.parse(
            "hf://mist-models/mist-28M-kcwb9le5-esol"
            "@e62653622a4a5efc951128c3652d8850d76f7379"
        ).pull()

    @pytest.fixture
    def inputs(self) -> list[Molecule]:
        return [Molecule(smi="CCO"), Molecule(smi="CC(=O)O")]

    def test_solubility(self, tool, obs):
        molecule, _ = obs
        prediction = tool(molecule)
        assert prediction.molecule == molecule.smi
        assert math.isfinite(prediction.properties["log_solubility"].value)
