"""Runnable examples included by docs/guides/testing.md."""

import math
from pathlib import Path

import pytest
import torch
from example_model import MyModelInput, MyModelOutput, MyModelTool

from nomad.testing import TorchModuleToolTests, assert_device


class TestPredictionChecks(TorchModuleToolTests):
    tool_class = MyModelTool

    @pytest.fixture
    def model_directory(self, model_directories) -> Path:
        return model_directories / "my-model-v1"

    @pytest.fixture
    def queries(self) -> list[MyModelInput]:
        return [MyModelInput(molecule="C")]

    def test_scores_are_finite(self, tool, input):
        assert math.isfinite(tool(input).score)


class TestFakePredictions(TorchModuleToolTests):
    tool_class = MyModelTool

    @pytest.fixture
    def model_directory(self, model_directories) -> Path:
        return model_directories / "my-model-v1"

    @pytest.fixture
    def queries(self) -> list[MyModelInput]:
        return [MyModelInput(molecule="C")]

    def fm_forward(self, forward, model_inputs):
        input_ids = model_inputs["input_ids"]
        return input_ids.new_full((len(input_ids), 1), 0.25, dtype=torch.float32)


class TestOneOffFake(TorchModuleToolTests):
    tool_class = MyModelTool

    @pytest.fixture
    def model_directory(self, model_directories) -> Path:
        return model_directories / "my-model-v1"

    @pytest.fixture
    def queries(self) -> list[MyModelInput]:
        return [MyModelInput(molecule="C")]

    def test_score_conversion(self, tool, input, mock_fm):
        mock_fm.return_value = torch.tensor([[0.75]], device=tool.device)
        assert tool(input).score == pytest.approx(0.75)


class TestReferencePredictions(TorchModuleToolTests):
    tool_class = MyModelTool

    @pytest.fixture
    def model_directory(self, model_directories) -> Path:
        return model_directories / "my-model-v1"

    @pytest.fixture
    def queries(self) -> tuple[list[MyModelInput], list[MyModelOutput]]:
        return (
            [MyModelInput(molecule="C"), MyModelInput(molecule="CC")],
            [MyModelOutput(score=0.25), MyModelOutput(score=0.75)],
        )

    def assert_output(self, input, output, expected_output=None):
        if expected_output is not None:
            assert output.score == pytest.approx(expected_output.score)


class TestPredictionTolerance(TorchModuleToolTests):
    tool_class = MyModelTool

    @pytest.fixture
    def model_directory(self, model_directories) -> Path:
        return model_directories / "my-model-v1"

    @pytest.fixture
    def queries(self) -> tuple[list[MyModelInput], list[MyModelOutput]]:
        return (
            [MyModelInput(molecule="C")],
            [MyModelOutput(score=0.2501)],
        )

    def assert_output(self, input, output, expected_output=None):
        if expected_output is not None:
            assert output.score == pytest.approx(expected_output.score, rel=1e-3)


class TestMultipleCheckpoints(TorchModuleToolTests):
    tool_class = MyModelTool

    @pytest.fixture(params=["my-model-v1", "my-model-v2"])
    def model_directory(self, model_directories, request) -> Path:
        return model_directories / request.param

    @pytest.fixture
    def queries(self) -> list[MyModelInput]:
        return [MyModelInput(molecule="C")]


class TestPreprocessing(TorchModuleToolTests):
    tool_class = MyModelTool

    @pytest.fixture
    def model_directory(self, model_directories) -> Path:
        return model_directories / "my-model-v1"

    @pytest.fixture
    def queries(self) -> list[MyModelInput]:
        return [MyModelInput(molecule="C")]

    def test_token_batch(self, tool, input_batched, device):
        tool.fm = tool.fm.to(device)
        tool.device = device
        with self.handle_meta_errors(device):
            encoded = tool.preprocess(input_batched)
            assert_device(encoded, [device])
