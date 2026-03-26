import torch

from src.attacks.backdoor import add_trigger, poison_batch


def test_add_trigger_sets_bottom_right_region():
    x = torch.zeros(2, 1, 8, 8)

    out = add_trigger(x, trigger_size=3, trigger_value=0.75)

    assert torch.all(out[:, :, 5:, 5:] == 0.75)
    assert torch.all(out[:, :, :5, :5] == 0.0)
    assert torch.all(x == 0.0)


def test_poison_batch_relabels_only_selected_examples():
    torch.manual_seed(0)
    x = torch.zeros(10, 1, 8, 8)
    y = torch.arange(10)

    x_poison, y_poison = poison_batch(
        x,
        y,
        poison_frac=0.3,
        target_label=7,
        trigger_size=2,
        trigger_value=1.0,
    )

    changed = (y_poison == 7) & (y != 7)
    assert changed.sum().item() == 3
    assert torch.all(x_poison[changed, :, 6:, 6:] == 1.0)
    assert torch.all(y_poison[~changed] == y[~changed])


def test_poison_batch_allows_zero_poison_fraction():
    x = torch.zeros(4, 1, 8, 8)
    y = torch.tensor([1, 2, 3, 4])

    x_poison, y_poison = poison_batch(
        x,
        y,
        poison_frac=0.0,
        target_label=0,
        trigger_size=2,
        trigger_value=1.0,
    )

    assert torch.equal(x_poison, x)
    assert torch.equal(y_poison, y)
