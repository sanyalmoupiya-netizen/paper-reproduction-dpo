# Direct Preference Optimization (DPO)

A small, transparent implementation of the DPO objective and a planned pretrained-language-model experiment.

**Paper:** Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, NeurIPS 2023.  
**Paper:** https://arxiv.org/abs/2305.18290

## Research question
Can a language model be aligned to pairwise preferences by directly optimizing a policy relative to a reference model, without separately fitting a reward model and running PPO?

## Repository status
- [x] DPO objective implementation
- [ ] Unit tests against a hand-computed example
- [ ] SFT baseline and preference dataset preparation
- [ ] Small-model DPO training and evaluation
- [ ] Preference win-rate and qualitative analysis

## Setup
```bash
python -m venv .venv
pip install -r requirements.txt
```

## Objective
For each prompt, the dataset provides a preferred (chosen) and dispreferred (rejected) completion. The implementation consumes sequence log-probabilities from the policy and reference models and computes the logistic DPO loss.

## Reproduction protocol
Use a fixed pretrained checkpoint and preference dataset. First produce an SFT checkpoint, then train DPO against a frozen copy of the reference policy. Keep prompts, decoding settings and evaluation set fixed. Compare SFT and DPO using held-out preference win rate, reward margin and human-readable samples.

The included module implements the mathematical loss only; it does not yet constitute a complete model-training reproduction.

## Citation
Rafailov et al. (2023), NeurIPS. https://arxiv.org/abs/2305.18290
