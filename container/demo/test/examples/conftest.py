"""Create the local checkpoint used by the testing guide."""

import pytest
import torch
from example_model import ScoreModel


@pytest.fixture(scope="session")
def example_checkpoint(tmp_path_factory):
    directory = tmp_path_factory.mktemp("my-model-v1")
    torch.save(ScoreModel().state_dict(), directory / "weights.pt")
    return directory
