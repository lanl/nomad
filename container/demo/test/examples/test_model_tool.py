"""Runnable examples included by docs/guides/testing.md."""

import json
import math
from pathlib import Path

import pytest
import torch
from example_model import MyModelInput, MyModelOutput, MyModelTool

from nomad.testing import TorchModuleToolTests, assert_device


class ModelToolTests(TorchModuleToolTests):
    tool_class = MyModelTool
    max_batch_size = 5
    batch_sizes = [1, 0.5, 1.0]  # Batch sizes 1, 3, and 5.

    @pytest.fixture
    def model_directory(self, model_directories) -> Path:
        return model_directories / "my-model-v1"

    @pytest.fixture
    def inputs(self) -> list[MyModelInput]:
        return [MyModelInput(molecule="C"), MyModelInput(molecule="CC")]


class TestPredictionChecks(ModelToolTests):
    def test_scores_are_finite(self, tool, input_batched, mock_fm):
        predictions = tool.batch(input_batched)
        assert all(math.isfinite(result.score) for result in predictions)
        mock_fm.assert_called()


class TestFakePredictions(ModelToolTests):
    def fm_forward(self, forward, model_inputs):
        input_ids = model_inputs["input_ids"]
        return input_ids.new_full((len(input_ids), 1), 0.25, dtype=torch.float32)


class TestForwardModes(TestFakePredictions):
    forward_modes = ["real", "mock"]

    def test_prediction_in_each_mode(self, tool, obs, mock_fm, forward_mode):
        item, _ = obs
        result = tool(item)
        assert math.isfinite(result.score)
        if forward_mode == "mock":
            assert result.score == pytest.approx(0.25)

        mock_fm.assert_called()
        model_inputs = mock_fm.call_args.args[0]
        assert model_inputs["input_ids"].shape[0] == 1

    def test_original_without_a_mock(self, tool, obs):
        item, _ = obs
        assert math.isfinite(tool(item).score)


class TestOneOffFake(ModelToolTests):
    def test_score_conversion(self, tool, obs, mock_fm):
        item, _ = obs
        mock_fm.return_value = torch.tensor([[0.75]], device=tool.device)
        assert tool(item).score == pytest.approx(0.75)
        mock_fm.assert_called()


class TestReferencePredictions(ModelToolTests):
    @pytest.fixture
    def outputs(self) -> list[MyModelOutput]:
        return [MyModelOutput(score=0.25), MyModelOutput(score=0.75)]

    def test_pipeline_and_model_inputs(self, tool, obs_batched, mock_fm):
        inputs, expected = obs_batched
        assert all(item.molecule for item in inputs)
        self.assert_pipeline(tool, inputs, expected, mock_fm)
        model_inputs = mock_fm.call_args.args[0]
        assert model_inputs["input_ids"].dtype == torch.long


class TestPredictionTolerance(TestReferencePredictions):
    def assert_output_equal(self, actual, expected):
        assert actual.score == pytest.approx(expected.score, rel=1e-3, abs=1e-6)


class TestMultipleCheckpoints(ModelToolTests):
    @pytest.fixture(params=["my-model-v1", "my-model-v2"])
    def model_directory(self, model_directories, request) -> Path:
        return model_directories / request.param

    @pytest.fixture
    def outputs(self, model_directory) -> list[MyModelOutput]:
        references = json.loads(
            (model_directory / "expected.json").read_text(encoding="utf-8")
        )
        return [MyModelOutput.model_validate(value) for value in references]


class TestPreprocessing(ModelToolTests):
    def test_token_batch(self, tool, input_batched, device):
        tool.fm = tool.fm.to(device)
        tool.device = device
        with self.skip_meta_failures(device):
            encoded = tool.preprocess(input_batched)
            assert_device(encoded, [device, torch.device("cpu")])
            assert encoded["input_ids"].shape[0] == len(input_batched)
            assert encoded["input_ids"].dtype == torch.long


class TestPredictionArtifacts(ModelToolTests):
    forward_modes = ["real"]

    def test_save_predictions(
        self,
        tool,
        input_batched,
        mock_fm,
        model_directory,
        forward_mode,
        tmp_path,
        request,
    ):
        import h5py
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        predictions = tool.batch(input_batched)
        scores = [prediction.score for prediction in predictions]
        molecules = [item.molecule for item in input_batched]

        with h5py.File(tmp_path / "predictions.h5", "w") as h5:
            h5.attrs["model_directory"] = str(model_directory)
            h5.attrs["forward_mode"] = forward_mode
            h5.attrs["device"] = str(tool.device)
            h5.attrs["test"] = request.node.nodeid
            h5.create_dataset("scores", data=scores)
            h5.create_dataset(
                "molecules", data=molecules, dtype=h5py.string_dtype("utf-8")
            )

        figure = Figure(figsize=(6, 3), layout="constrained")
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        axis.bar(range(len(scores)), scores)
        axis.set_xticks(range(len(molecules)), molecules)
        axis.set(xlabel="Molecule", ylabel="Predicted score")
        figure.savefig(tmp_path / "predictions.png")

        # Write artifacts before checking values so failures remain inspectable.
        assert len(predictions) == len(input_batched)
        assert all(math.isfinite(score) for score in scores)
        mock_fm.assert_called()
