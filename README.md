# Direct Preference Optimization (DPO)

A small-scale implementation and experiment for **Direct Preference Optimization**, including the core mathematical objective, unit tests, and a Google Colab training notebook.

> **Scope:** This is an educational, small-scale reproduction of the DPO training procedure. It is not a full reproduction of the original paper's large-scale experiments.

## Paper

Rafailov et al., **[Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)**, NeurIPS 2023.

## What this repository demonstrates

DPO aligns a language model using pairwise preference data (chosen vs. rejected completions) without separately fitting a reward model and running a PPO-based RLHF loop. It optimizes the policy relative to a frozen reference model.

This repository contains:

- A PyTorch implementation of completion-level autoregressive log-probabilities.
- The DPO loss and detached implicit-reward calculations.
- Unit tests for the objective and masking behavior.
- A Colab notebook that fine-tunes a small pretrained model with LoRA.
- A recorded small-scale experiment with held-out preference metrics.

## Repository layout

```text
.
├── notebooks/
│   └── dpo_colab.ipynb       # End-to-end Colab experiment
├── src/
│   └── dpo.py                # Sequence log-probabilities and DPO objective
├── tests/
│   └── test_dpo.py           # Unit tests
├── results.json              # Recorded experiment configuration and metrics
├── requirements.txt
└── README.md
```

## Mathematical formulation

For a prompt (x), let (y_w) be the preferred completion and (y_l) the rejected completion. DPO uses a trainable policy (pi_\theta) and a frozen reference policy (pi_{\mathrm{ref}}).

Define the policy/reference log-ratio difference:

```math
z = \beta \left[
\log \frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-
\log \frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right].
```

The per-pair DPO objective is:

```math
\mathcal{L}_{\mathrm{DPO}} = -\log \sigma(z).
```

Here, \(\beta\) controls the strength of the reference-policy constraint. The implementation works with **summed completion-token log-probabilities**. Causal next-token shifting is applied, and prompt/padding positions are excluded from the score.

## Run the unit tests

Python 3.10+ is recommended.

```bash
python -m venv .venv

# Windows
.venv\\Scripts\\activate

# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
python -m pytest -q
```

## Run the Colab experiment

Open **[notebooks/dpo_colab.ipynb in Google Colab](https://colab.research.google.com/github/sanyalmoupiya-netizen/paper-reproduction-dpo/blob/main/notebooks/dpo_colab.ipynb)**.

1. Select a GPU runtime (the recorded run used a Tesla T4).
2. Execute the notebook cells in order.
3. The baseline loads `Qwen/Qwen2.5-0.5B-Instruct`.
4. It uses 400 training preference pairs and 80 held-out evaluation pairs from `HuggingFaceH4/ultrafeedback_binarized`.
5. The policy is adapted using LoRA (rank 8); a frozen copy of the initial checkpoint supplies reference log-probabilities.
6. The baseline uses one epoch, \(\beta=0.1\), and random seed 42.

The notebook saves the LoRA adapter and exports `results.json`. Model weights are intentionally not stored in this Git repository.

## Experiment results

<small>Recorded Colab run · Tesla T4 · seed 42 · 400 train pairs · 80 evaluation pairs</small>

| Metric | Before DPO | After DPO |
|---|---:|---:|
| Preference accuracy | 42.50% | **43.75%** |
| Mean chosen − rejected log-probability | -15.6426 | **-15.3693** |

Additional training details:

| Setting | Value |
|---|---:|
| Base model | Qwen2.5-0.5B-Instruct |
| Dataset | UltraFeedback binarized |
| Epochs | 1 |
| Beta | 0.1 |
| Mean training loss | 0.6861 |
| LoRA rank | 8 |
| Random seed | 42 |

### Interpretation

On this run, held-out preference accuracy increased by **1.25 percentage points**, from 42.50% to 43.75%. The mean chosen-minus-rejected log-probability margin also moved upward by approximately **0.2733**.

This is a modest change, not evidence of a strong or statistically reliable alignment improvement. The evaluation set contains only 80 pairs, and summed sequence log-probabilities can be affected by completion length. The margin remains negative. Larger evaluation sets, multiple random seeds, length-normalized diagnostics, and beta ablations are needed before drawing stronger conclusions.

The exact recorded configuration and metrics are available in [`results.json`](results.json).

## Implementation notes

- The reference model is frozen and initialized from the same base checkpoint as the policy.
- LoRA adapters are the only trainable policy parameters.
- Completion tokens are scored; prompt and padding labels use `-100`.
- The DPO objective uses the policy/reference log-ratio difference for chosen and rejected completions.
- The Colab notebook includes a finite-loss guard to stop training if numerical instability appears.

## Limitations and next experiments

This project is intentionally small enough to run as a learning exercise on a Colab GPU. It does not reproduce the original paper's full model scale, data volume, training budget, or evaluation protocol.

Useful extensions:

- Run multiple seeds and report mean and standard deviation.
- Compare several beta values (for example 0.05, 0.1, and 0.2).
- Increase the held-out evaluation set.
- Add generation-based qualitative comparisons.
- Add length-aware diagnostics and a more comprehensive evaluation protocol.

## References

- Rafailov et al. (2023), [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290).
- [UltraFeedback binarized dataset](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized).
- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
