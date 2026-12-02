"""Create local checkpoints used by the testing guide."""

import json

import pytest
import torch
from example_model import ScoreModel


@pytest.fixture(scope="session")
def model_directories(tmp_path_factory):
    root = tmp_path_factory.mktemp("example-models")
    for name, scale in (("my-model-v1", 1.0), ("my-model-v2", 2.0)):
        directory = root / name
        directory.mkdir()
        torch.save(ScoreModel(scale).state_dict(), directory / "weights.pt")
        references = [{"score": 0.25 * scale}, {"score": 0.75 * scale}]
        (directory / "expected.json").write_text(
            json.dumps(references), encoding="utf-8"
        )
    return root
