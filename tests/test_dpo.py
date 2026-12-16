import pytest
import torch

from src.dpo import dpo_loss, sequence_logps


def test_dpo_prefers_chosen_when_policy_improves_chosen_relative_to_rejected():
    policy_chosen = torch.tensor([-0.5])
    policy_rejected = torch.tensor([-1.5])
    reference_chosen = torch.tensor([-1.0])
    reference_rejected = torch.tensor([-1.0])
    loss, chosen_reward, rejected_reward = dpo_loss(
        policy_chosen, policy_rejected,
        reference_chosen, reference_rejected,
    )
    assert chosen_reward.item() > rejected_reward.item()
    assert loss.item() < torch.log(torch.tensor(2.0)).item()


def test_equal_policy_and_reference_give_log_two_loss():
    values = torch.tensor([-1.0, -0.5])
    loss, chosen, rejected = dpo_loss(values, values, values, values)
    torch.testing.assert_close(loss, torch.tensor(torch.log(torch.tensor(2.0))))
    assert torch.equal(chosen, torch.zeros_like(chosen))
    assert torch.equal(rejected, torch.zeros_like(rejected))


def test_loss_is_finite_and_differentiable():
    pc = torch.tensor([-0.8], requires_grad=True)
    pr = torch.tensor([-1.2], requires_grad=True)
    rc = torch.tensor([-1.0])
    rr = torch.tensor([-1.0])
    loss, _, _ = dpo_loss(pc, pr, rc, rr, beta=0.2)
    loss.backward()
    assert torch.isfinite(loss)
    assert pc.grad is not None and pr.grad is not None


def test_sequence_logps_masks_prompt_and_padding_positions():
    logits = torch.zeros(1, 4, 5)
    labels = torch.tensor([[1, 2, 3, -100]])
    completion_mask = torch.tensor([[0, 0, 1, 0]])
    result = sequence_logps(logits, labels, completion_mask)
    torch.testing.assert_close(result, torch.tensor([-torch.log(torch.tensor(5.0))]))


def test_invalid_beta_raises():
    values = torch.tensor([-1.0])
    with pytest.raises(ValueError):
        dpo_loss(values, values, values, values, beta=0.0)
