# Direct Preference Optimization (DPO)

A reference implementation of the DPO objective and masked autoregressive sequence log-probabilities.

**Paper:** Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, NeurIPS 2023.  
https://arxiv.org/abs/2305.18290

## Research question
Can a language model be aligned to pairwise human preferences by optimizing a policy relative to a frozen reference policy, without separately training a reward model and running PPO?

## Mathematics
DPO starts from the KL-regularized reward objective. Its optimal policy satisfies:
`\pi^*(y|x) \propto \pi_{ref}(y|x)\exp(r(x,y)/\beta)`.
Rearranging expresses reward through the policy/reference log-ratio. Substituting this into the Bradley-Terry preference model yields:
`-log sigmoid( beta * (logpi_chosen-logref_chosen-logpi_rejected+logref_rejected) )`.

The implementation accepts summed completion log-probabilities, not raw logits. `sequence_logps` performs next-token shifting and masks ignored labels and prompt/padding positions.

## Repository status
- [x] Numerically stable DPO loss
- [x] Sequence log-probability helper with completion masking
- [x] Tests for reward ordering, reference equality, gradients and masking
- [ ] Pretrained SFT + DPO training pipeline
- [ ] Held-out preference evaluation and beta ablations
- [ ] Reproduction report

## Setup and tests
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

## Reproduce the objective tests
`tests/test_dpo.py` verifies that when the policy improves the chosen response relative to the rejected response, the chosen implicit reward is higher; when policy equals reference, the loss is log(2); gradients flow through policy log-probabilities; and prompt/padding tokens are excluded from sequence log-probabilities.

## Next experimental protocol
1. Load one pretrained causal language model and create an SFT checkpoint.
2. Freeze a copy of the SFT checkpoint as the reference policy.
3. Prepare chosen/rejected prompt-completion pairs, ensuring only completion tokens contribute to log-probabilities.
4. Train the policy with DPO at fixed beta values (for example 0.05, 0.1 and 0.2).
5. Evaluate held-out preference accuracy, implicit reward margin, KL divergence and qualitative generations against the SFT baseline.

The full model-training experiment is not implemented yet. Do not describe this repository as a completed reproduction or report unmeasured results.

## Citation
Rafailov et al. (2023), NeurIPS. https://arxiv.org/abs/2305.18290

## Run the end-to-end experiment (Google Colab)

The repository includes an executable notebook: **[`notebooks/dpo_colab.ipynb`](notebooks/dpo_colab.ipynb)**.

1. Open the notebook in GitHub and choose **Open in Colab** (or upload the notebook to Colab).
2. In Colab, select **Runtime → Change runtime type → GPU**.
3. Run the cells from top to bottom. The baseline uses Qwen2.5-0.5B-Instruct, a 400-pair training subset and an 80-pair held-out subset of UltraFeedback, one epoch, and \u03b2 = 0.1.
4. Save the generated `results.json` in the repository. Do not commit model weight files; they are large. Upload weights to a model hub if you want to publish the checkpoint.

The notebook reports held-out preference accuracy and mean chosen-minus-rejected log-probability margin before and after DPO. These are small-scale educational experiment results, not results from the original paper's full-scale training setup.

### Reproducibility notes

- Random seed: 42 (Python, NumPy, and PyTorch).
- The reference model is a frozen copy of the initial policy checkpoint. The policy is adapted using LoRA (rank 8) to reduce trainable parameters and improve memory/numerical stability on Colab GPUs.
- Prompt and padding tokens are excluded from completion log-probability calculations.
- Record the Colab GPU type and package versions alongside your results when publishing them.
- The notebook has been committed, but its training run must be executed in Colab before numerical results can be reported.
