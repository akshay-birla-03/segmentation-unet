import torch

from segunet.losses import BCEDiceLoss, dice_loss
from segunet.metrics import dice_coefficient, iou, pixel_accuracy, threshold_logits


def test_dice_perfect_overlap():
    m = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    assert dice_coefficient(m, m) == 1.0


def test_dice_disjoint():
    a = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    b = torch.tensor([[0.0, 1.0], [0.0, 0.0]])
    assert dice_coefficient(a, b) < 1e-6


def test_dice_half_overlap_known_value():
    # pred has 2 pixels, target has 2 pixels, they share 1 -> Dice = 2*1/4 = 0.5
    pred = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    target = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    assert abs(dice_coefficient(pred, target) - 0.5) < 1e-5


def test_iou_perfect_and_disjoint():
    m = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    assert iou(m, m) == 1.0
    other = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    assert iou(m, other) < 1e-6


def test_iou_half_overlap_known_value():
    # shared 1, union 3 -> IoU = 1/3
    pred = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    target = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    assert abs(iou(pred, target) - (1.0 / 3.0)) < 1e-5


def test_both_empty_returns_one():
    z = torch.zeros(2, 2)
    assert dice_coefficient(z, z) == 1.0
    assert iou(z, z) == 1.0


def test_pixel_accuracy():
    pred = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    target = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    assert abs(pixel_accuracy(pred, target) - 0.75) < 1e-6


def test_threshold_logits():
    logits = torch.tensor([[-10.0, 10.0]])  # sigmoid -> ~0 and ~1
    out = threshold_logits(logits, 0.5)
    assert out.tolist() == [[0.0, 1.0]]
    assert set(torch.unique(out).tolist()).issubset({0.0, 1.0})


def test_dice_loss_range_and_perfect():
    # A confident correct prediction gives near-zero dice loss.
    target = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
    logits = torch.tensor([[[[10.0, 10.0], [-10.0, -10.0]]]])
    loss = dice_loss(logits, target)
    assert 0.0 <= loss.item() < 0.05


def test_dice_loss_decreases_over_steps():
    torch.manual_seed(0)
    target = (torch.rand(4, 1, 16, 16) > 0.5).float()
    logits = torch.zeros(4, 1, 16, 16, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=0.5)
    first = dice_loss(logits, target).item()
    for _ in range(30):
        opt.zero_grad()
        loss = dice_loss(logits, target)
        loss.backward()
        opt.step()
    last = dice_loss(logits, target).item()
    assert last < first - 0.1


def test_bce_dice_loss_decreases():
    torch.manual_seed(0)
    target = (torch.rand(4, 1, 16, 16) > 0.5).float()
    logits = torch.zeros(4, 1, 16, 16, requires_grad=True)
    crit = BCEDiceLoss()
    opt = torch.optim.Adam([logits], lr=0.5)
    first = crit(logits, target).item()
    for _ in range(30):
        opt.zero_grad()
        loss = crit(logits, target)
        loss.backward()
        opt.step()
    assert crit(logits, target).item() < first - 0.1
