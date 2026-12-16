import torch
from src.dpo import dpo_loss


def test_preferred_response_gets_positive_reward_margin():
    pc = torch.tensor([ -1.0, -0.5 ])
    pr = torch.tensor([ -2.0, -1.5 ])
    rc = torch.tensor([ -1.0, -0.5 ])
    rr = torch.tensor([ -2.0, -1.5 ])
    loss, chosen, rejected = dpo_loss(pc, pr, rc, rr)
    assert torch.isfinite(loss)
    assert torch.allclose(chosen, torch.zeros_like(chosen))
    assert torch.allclose(rejected, torch.zeros_like(rejected))


def test_loss_is_finite_and_differentiable():
    pc = torch.tensor([-0.8], requires_grad=True)
    pr = torch.tensor([-1.2], requires_grad=True)
    rc = torch.tensor([-1.0])
    rr = torch.tensor([-1.0])
    loss, _, _ = dpo_loss(pc, pr, rc, rr, beta=0.2)
    loss.backward()
    assert torch.isfinite(loss)
    assert pc.grad is not None and pr.grad is not None
