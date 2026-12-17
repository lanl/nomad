import pytest
import torch

from nomad.testing import TorchModuleToolTests

from . import test_mnist_adapter as basic
from .adapter import ClassifyDigitAdapter, Digit, DigitInput
from .model import ClassifyDigit, ClassifyDigitAdapterRandom

# The shared model_directory fixture depends on digit_model.
digit_model = basic.digit_model


def test_random_adapter_reuses_checkpoint(tmp_path):
    checkpoint = str(tmp_path / "mnist")
    first = ClassifyDigitAdapterRandom.from_pretrained(checkpoint)
    second = ClassifyDigitAdapterRandom.from_pretrained(checkpoint)

    torch.testing.assert_close(first.fm.state_dict(), second.fm.state_dict())


class TestWithoutRepeatedLoading(basic.TestDigitClassifierAdapter):
    test_from_pretrained_multiple_times = None


class TestWithMockForward(TorchModuleToolTests):
    tool_class = ClassifyDigitAdapter
    queries = basic.TestDigitClassifierAdapter.queries
    model_directory = basic.TestDigitClassifierAdapter.model_directory

    def fm_forward(self, forward, images):
        """Mock the forward pass by always predicting 7"""
        logits = images.new_zeros((len(images), 10))
        logits[:, 7] = 1
        return logits

    def test_predicts_seven(self, tool, input, mock_fm):
        """Check that the mocked model always predicts 7"""
        assert tool(input).digit == 7
        mock_fm.assert_called_once()
        (images,) = mock_fm.call_args.args
        torch.testing.assert_close(images, input.image.reshape(1, 1, 28, 28))

    def test_predicts_unmocked(self, tool, input_batched):
        """Check that the real model doesn't always predict 7"""
        ys = tool.batch(input_batched)
        assert not all(y.digit == 7 and y.logits[7] == 1 for y in ys)


class TestCheckOutputs(TorchModuleToolTests):
    tool_class = ClassifyDigitAdapter
    model_directory = basic.TestDigitClassifierAdapter.model_directory

    @pytest.fixture
    def queries(self):
        return [
            DigitInput(image=torch.zeros(28, 28)),
            DigitInput(image=torch.ones(28, 28)),
        ]

    def assert_output(self, input: DigitInput, output: Digit, expected_output=None):
        assert 0 <= output.digit and output.digit <= 9, "Digit must be between 0 and 9"
        assert len(output.logits) == 10, "there are 10 digits"


class TestReferencePredictions(TorchModuleToolTests):
    tool_class = ClassifyDigitAdapter
    model_directory = basic.TestDigitClassifierAdapter.model_directory

    @pytest.fixture
    def queries(self):
        # Contrived input/outputs to make mocking easier
        digits = [2, 3, 5]

        def one_hot_logits(digit):
            return [float(digit == i) for i in range(10)]

        inputs = [DigitInput(image=d * torch.ones(28, 28)) for d in digits]
        outputs = [Digit(digit=d, logits=one_hot_logits(d)) for d in digits]

        return inputs, outputs

    def fm_forward(self, forward, images: torch.Tensor):
        # contrived mock to extract the expected digit
        logits = images.new_zeros((len(images), 10))
        digits = images.flatten(1).mean(1).round().long()
        logits.scatter_(1, digits.unsqueeze(1), 1.0)
        return logits

    def assert_output(self, input: DigitInput, output: Digit, expected_output=None):
        assert 0 <= output.digit and output.digit <= 9, "Digit must be between 0 and 9"
        assert len(output.logits) == 10, "there are 10 digits"

        if expected_output is not None:
            assert output.digit == expected_output.digit
            assert output.logits == pytest.approx(expected_output.logits, abs=1e-5)


class TestMultipleCheckpoints(TorchModuleToolTests):
    tool_class = ClassifyDigitAdapter
    queries = basic.TestDigitClassifierAdapter.queries

    @pytest.fixture(scope="class", params=[8, 32], ids=["dense-8", "dense-32"])
    @classmethod
    def model_directory(cls, request, tmp_path_factory):
        n_dense = request.param
        model = ClassifyDigit(n_cnn=4, n_dense=n_dense)
        return model.save_model(tmp_path_factory.mktemp(f"mnist-dense-{n_dense}"))


class TestMetaDevice(TorchModuleToolTests):
    tool_class = ClassifyDigitAdapter
    queries = basic.TestDigitClassifierAdapter.queries
    model_directory = basic.TestDigitClassifierAdapter.model_directory

    def test_pixel_range(self, tool, input_batched, device):
        tool.device = device
        images = tool.preprocess(input_batched)
        assert images.device == device
        with self.handle_meta_errors(device):
            assert images.amin().item() >= 0
            assert images.amax().item() <= 1
