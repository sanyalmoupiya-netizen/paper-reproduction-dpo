"""Direct Preference Optimization objective and sequence log-probabilities.

The loss consumes one summed completion log-probability per example.
Prompt and padding tokens must be excluded when constructing those values.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def sequence_logps(logits: torch.Tensor, labels: torch.Tensor,
                   completion_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Compute summed autoregressive token log-probabilities per sequence.

    logits: [B, L, vocabulary]
    labels: [B, L], with -100 ignored
    completion_mask: optional [B, L] boolean/0-1 mask; 1 means score token.
    """
    if logits.ndim != 3 or labels.ndim != 2:
        raise ValueError("logits must be [B,L,V] and labels must be [B,L]")
    if logits.shape[:2] != labels.shape:
        raise ValueError("logits and labels batch/sequence dimensions must match")
    if logits.shape[1] < 2:
        raise ValueError("sequence length must be at least 2")
    if completion_mask is not None and completion_mask.shape != labels.shape:
        raise ValueError("completion_mask must have the same shape as labels")

    shifted_logits = logits[:, :-1, :].float()
    shifted_labels = labels[:, 1:]
    valid = shifted_labels.ne(-100)

    if completion_mask is not None:
        valid = valid & completion_mask[:, 1:].bool()

    safe_labels = shifted_labels.masked_fill(~valid, 0)
    token_logps = F.log_softmax(shifted_logits, dim=-1).gather(
        dim=-1, index=safe_labels.unsqueeze(-1)
    ).squeeze(-1)
    return (token_logps * valid).sum(dim=-1)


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
