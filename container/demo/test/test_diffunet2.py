"""Exercise the DiffUnet2 adapter with a small local checkpoint."""

from pathlib import Path

import pytest
import torch
from nomad_demo import diffunet2
from nomad_demo.ddpm import DDPMPredictor

from nomad.testing import TorchModuleToolTests
from nomad.well_format import AutoRegressiveInput, Domain, WellFormat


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
    def queries(self) -> tuple[list[AutoRegressiveInput], list[WellFormat]]:
        examples = [(1.0, 0.0), (2.0, 2.0)]
        inputs = [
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
            for duration, density in examples
        ]

        outputs = [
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
            for duration, density in examples
        ]
        return inputs, outputs

    def assert_output(self, input, output, expected_output=None):
        if expected_output is not None:
            assert output.model_dump(
                exclude={"t0_fields"}
            ) == expected_output.model_dump(exclude={"t0_fields"})
            torch.testing.assert_close(
                output.t0_fields, expected_output.t0_fields, check_device=False
            )
