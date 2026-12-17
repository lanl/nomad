"""Runnable example included by docs/guides/testing.md."""

import math
from pathlib import Path

import pytest
from example_model import MyModelInput, MyModelTool

from nomad.testing import TorchModuleToolTests


class TestPredictionChecks(TorchModuleToolTests):
    tool_class = MyModelTool

    @pytest.fixture
    def model_directory(self, example_checkpoint) -> Path:
        return example_checkpoint

    @pytest.fixture
    def queries(self) -> list[MyModelInput]:
        return [MyModelInput(molecule="C")]

    def test_scores_are_finite(self, tool, input):
        assert math.isfinite(tool(input).score)
