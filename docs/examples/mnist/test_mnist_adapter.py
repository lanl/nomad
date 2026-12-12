import pytest
import torch

from nomad.fm_base_tool import default_device
from nomad.testing import TorchModuleToolTests

from .adapter import ClassifyDigitAdapter, DigitInput
from .model import ClassifyDigit


@pytest.fixture(scope="module")
def digit_model():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        return ClassifyDigit(n_cnn=32, n_dense=64).eval()


class TestDigitClassifierAdapter(TorchModuleToolTests):
    tool_class = ClassifyDigitAdapter
    max_batch_size = 8

    @pytest.fixture()
    def queries(self) -> list[DigitInput]:
        # For testing, generate 3 random inputs
        generator = torch.Generator().manual_seed(42)
        return [
            DigitInput(image=torch.rand((28, 28), generator=generator))
            for _ in range(3)
        ]

    @pytest.fixture(scope="class")
    @classmethod
    def model_directory(cls, digit_model, tmp_path_factory):
        # Construct a ClassifyDigit and then save into tmp_path
        # - We're going to set the scope of the fixture to class, so we
        #   only build the model directory once, and then reuse it for
        #   all tests under TestDigitClassifierAdapter
        # - For simplicity, this tests a randomly initialized instance.
        return digit_model.save_model(tmp_path_factory.mktemp("mnist"))

    def test_check_digit_shape(
        self,
        tool: ClassifyDigitAdapter,
        input_batched: list[DigitInput],
    ):
        # Use the `tool` and `input_batched` to get an instance of the adapter to test

        # Move the tool to the default device
        tool.fm.to(default_device())

        # Run the inputs through the adapter, then check that each prediction is viable
        for predict in tool.batch(input_batched):
            assert 0 <= predict.digit and predict.digit <= 9, (
                "Digits are be between 0 and 9"
            )
            assert len(predict.logits) == 10, "There are 10 possible digits"
