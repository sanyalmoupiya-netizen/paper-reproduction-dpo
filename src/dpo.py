"""Direct Preference Optimization loss.

Inputs are per-example sequence log-probabilities (not token logits).
The reference policy is frozen and evaluated without gradients by the caller.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def dpo_loss(policy_chosen_logps: torch.Tensor,
             policy_rejected_logps: torch.Tensor,
             reference_chosen_logps: torch.Tensor,
             reference_rejected_logps: torch.Tensor,
             beta: float = 0.1,
             label_smoothing: float = 0.0,
             reduction: str = "mean"):
    """Return (loss, chosen_rewards, rejected_rewards).

    DPO logit = beta * [(log pi(y+|x)-log pi_ref(y+|x))
                      -(log pi(y-|x)-log pi_ref(y-|x))]
    """
    tensors = (policy_chosen_logps, policy_rejected_logps,
               reference_chosen_logps, reference_rejected_logps)
    if any(t.shape != tensors[0].shape for t in tensors):
        raise ValueError("all log-probability tensors must have the same shape")
    if beta <= 0:
        raise ValueError("beta must be positive")
    if not 0.0 <= label_smoothing < 0.5:
        raise ValueError("label_smoothing must be in [0, 0.5)")

    chosen_log_ratio = policy_chosen_logps - reference_chosen_logps
    rejected_log_ratio = policy_rejected_logps - reference_rejected_logps
    logits = beta * (chosen_log_ratio - rejected_log_ratio)

    losses = (
        -F.logsigmoid(logits) * (1.0 - label_smoothing)
        -F.logsigmoid(-logits) * label_smoothing
    )
    chosen_rewards = beta * chosen_log_ratio.detach()
    rejected_rewards = beta * rejected_log_ratio.detach()

    if reduction == "mean":
        loss = losses.mean()
    elif reduction == "sum":
        loss = losses.sum()
    elif reduction == "none":
        loss = losses
    else:
        raise ValueError("reduction must be 'mean', 'sum' or 'none'")
    return loss, chosen_rewards, rejected_rewards
