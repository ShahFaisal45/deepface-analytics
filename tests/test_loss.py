import torch

from deepface_analytics.training.losses import MultiTaskLoss


def test_loss_ignores_missing_labels() -> None:
    predictions = {
        "emotion": torch.randn(2, 7, requires_grad=True),
        "age": torch.randn(2, 101, requires_grad=True),
        "gender": torch.randn(2, 2, requires_grad=True),
        "mask": torch.randn(2, 2, requires_grad=True),
        "eyeglasses": torch.randn(2, 2, requires_grad=True),
    }
    labels = {
        "emotion": torch.tensor([3, -1]),
        "age": torch.tensor([-1.0, 30.0]),
        "gender": torch.tensor([-1, -1]),
        "mask": torch.tensor([-1, -1]),
        "eyeglasses": torch.tensor([-1, -1]),
    }
    valid = {
        "emotion": torch.tensor([True, False]),
        "age": torch.tensor([False, True]),
        "gender": torch.tensor([False, False]),
        "mask": torch.tensor([False, False]),
        "eyeglasses": torch.tensor([False, False]),
    }
    loss, details = MultiTaskLoss()(predictions, labels, valid)
    loss.backward()
    assert set(details) == {"emotion", "age"}
    assert torch.isfinite(loss)

