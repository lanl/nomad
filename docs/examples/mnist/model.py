import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from filelock import FileLock
from torch import nn

from .adapter import ClassifyDigitAdapter


class ClassifyDigit(nn.Module):
    def __init__(self, n_cnn: int, n_dense: int):
        super().__init__()
        self.n_cnn = n_cnn
        self.n_dense = n_dense
        self.nn = nn.Sequential(
            nn.Conv2d(1, n_cnn, kernel_size=3),
            nn.ReLU(),
            nn.Conv2d(n_cnn, n_cnn, kernel_size=3),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(12 * 12 * n_cnn, n_dense),
            nn.ReLU(),
            nn.Linear(n_dense, 10),
        )

    def forward(self, input: torch.Tensor):
        return self.nn(input)

    def save_model(self, model_directory: Path):
        # Save a config file, so we can reconstruct the network
        config = {
            "n_cnn": self.n_cnn,
            "n_dense": self.n_dense,
        }
        with open(model_directory / "config.json", "w") as fid:
            json.dump(config, fid)

        # Save the network's weights
        torch.save(self.state_dict(), model_directory / "weights.pt")
        return model_directory


class ClassifyDigitAdapterRandom(ClassifyDigitAdapter):
    """Create a random checkpoint on first load and reuse it on later loads."""

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
        directory = Path(pretrained_model_name_or_path)
        weights = directory / "weights.pt"
        if not weights.exists():
            directory.mkdir(parents=True, exist_ok=True)
            with FileLock(directory / ".init.lock"):
                if not weights.exists():
                    config = directory / "config.json"
                    settings = (
                        json.loads(config.read_text())
                        if config.exists()
                        else {"n_cnn": 32, "n_dense": 64}
                    )
                    model = ClassifyDigit(**settings)
                    with TemporaryDirectory(dir=directory) as tmp:
                        staged = model.save_model(Path(tmp))
                        if not config.exists():
                            (staged / "config.json").replace(config)
                        (staged / "weights.pt").replace(weights)

        return super().from_pretrained(pretrained_model_name_or_path, **kwargs)
