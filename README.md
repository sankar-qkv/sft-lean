# Supervised Fine-Tuning of Qwen3-4B for Lean 4 Theorem Proving

This repository contains the full pipeline for fine-tuning **Qwen3-4B** to generate formal proofs in **Lean 4 with Mathlib**, and for evaluating it on the **miniF2F** benchmark with a Lean-based verifier.

On the miniF2F test set, QLoRA fine-tuning on 10,000 verified proofs raised **pass@8 from 2.87% to 38.93%** (7 → 95 of 244 problems). Training took about 3 hours on a single NVIDIA T4.

| Resource | Link |
|---|---|
| Fine-tuned adapter (LoRA, rank 16) | [huggingface.co/iamsan06/qwen3-4b-lean-e1](https://huggingface.co/iamsan06/qwen3-4b-lean-e1) |
| Base model | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) |
| Training data | [Goedel-LM/Lean-workbook-proofs](https://huggingface.co/datasets/Goedel-LM/Lean-workbook-proofs) |
| Evaluation benchmark | miniF2F, Lean 4 version from [DeepSeek-Prover-V1.5](https://github.com/deepseek-ai/DeepSeek-Prover-V1.5) |

## Results

Evaluation on miniF2F (244 validation and 244 test problems): 8 samples per problem, temperature 0.7, top-p 0.95, top-k 20, at most 1,024 new tokens. A problem is counted as solved only if Lean v4.9.0-rc1 accepts the complete proof with no errors and no `sorry`.

| Split | Model | pass@1 | pass@8 | Solved |
|---|---|---|---|---|
| Validation | Qwen3-4B (base) | 0.15% | 0.82% | 2 / 244 |
| Validation | Qwen3-4B + QLoRA SFT | **24.13%** | **40.57%** | **99 / 244** |
| Test | Qwen3-4B (base) | 0.56% | 2.87% | 7 / 244 |
| Test | Qwen3-4B + QLoRA SFT | **22.49%** | **38.93%** | **95 / 244** |

Every problem solved by the base model is also solved by the fine-tuned model. For reference, DeepSeek-Prover-V1.5-SFT (7B) reports about 48% on the miniF2F test set at pass@32.

### Failure analysis

All 3,904 attempts per model were grouped by the error Lean reported. The groups come from keywords in the error messages, so they are approximate.

| Outcome | Base | Fine-tuned |
|---|---|---|
| Passed | 0% | 23% |
| Valid Lean, tactic not strong enough | 14% | 42% |
| Invalid Lean (syntax, unknown identifiers, type errors) | 33% | 18% |
| Truncated at the 1,024-token limit | 49% | 12% |
| `sorry` or not a proof | 5% | 1% |
| Timeout | 0% | 4% |

Before fine-tuning, 86% of attempts were not valid proofs: they were truncated, invalid Lean or `sorry`. After fine-tuning, this fell to 31%. Most remaining failures are well-formed Lean in which the chosen tactic (`linarith`, `omega`, `nlinarith`) fails to close the goal.

### Results by problem source (validation and test combined)

| Source | Solved | Rate |
|---|---|---|
| `mathd_algebra` | 78 / 140 | 56% |
| `mathd_numbertheory` | 70 / 120 | 58% |
| `algebra` | 16 / 36 | 44% |
| `induction` | 5 / 16 | 31% |
| `numbertheory` | 3 / 16 | 19% |
| AMC 12 | 16 / 90 | 18% |
| AIME | 4 / 30 | 13% |
| IMO | 2 / 40 | 5% |

Example: a proof generated for IMO 1964 Problem 2. The statement was given, and the model produced the proof.

```lean
theorem imo_1964_p2 (a b c : ℝ) (h₀ : 0 < a ∧ 0 < b ∧ 0 < c) (h₁ : c < a + b) (h₂ : b < a + c)
    (h₃ : a < b + c) :
    a ^ 2 * (b + c - a) + b ^ 2 * (c + a - b) + c ^ 2 * (a + b - c) ≤ 3 * a * b * c := by
  nlinarith [sq_nonneg (a - b), sq_nonneg (b - c), sq_nonneg (c - a),
    mul_pos h₀.1 h₀.2.1, mul_pos h₀.2.1 h₀.2.2, mul_pos h₀.1 h₀.2.2,
    mul_pos (sub_pos.mpr h₁) (sub_pos.mpr h₂),
    mul_pos (sub_pos.mpr h₂) (sub_pos.mpr h₃),
    mul_pos (sub_pos.mpr h₃) (sub_pos.mpr h₁)]
```

## Method

### Data

- **Source.** Complete, compiler-verified Lean 4 proofs of Lean Workbook problems, released by the Goedel-Prover project.
- **Decontamination.** Statements were normalized (theorem name and whitespace removed) and compared with miniF2F. Three overlapping problems were removed, along with duplicate statements.
- **Split.** 95/5 train/validation with seed 42: 19,296 training and 1,016 validation examples.
- **Preprocessing.** Lean comments (`/- … -/` and `--`) were removed from the proofs. This reduced the mean length from 605 to 349 tokens and cut training step time by 43%.
- **Training subset.** The first 10,000 examples of the shuffled training split.

### Prompt format

- **User turn:** the instruction *"Complete the following Lean 4 proof. Reply with Lean code only."* followed by the Lean header and theorem statement in a ```` ```lean4 ```` block.
- **Assistant turn:** pre-filled with ```` ```lean4 ````, the header and the statement up to `:= by`. The model therefore generates only the proof and cannot alter the statement.
- **Stopping:** generation stops at the closing ```` ``` ````.
- **Thinking mode:** disabled (`enable_thinking=False`).

### Training

| Setting | Value |
|---|---|
| Method | QLoRA: 4-bit NF4 base with double quantization, fp16 compute |
| LoRA | rank 16, alpha 32, dropout 0.05; `q/k/v/o/gate/up/down_proj` |
| Loss | Cross-entropy on proof tokens only (prompt tokens masked) |
| Optimizer | AdamW, learning rate 2e-4, cosine schedule, 3% warmup |
| Batch | 1 × 16 gradient-accumulation steps (effective 16) |
| Length / epochs | 1,280 tokens maximum; 1 epoch (625 steps) |
| Hardware | 1 × NVIDIA T4 (16 GB): 18.5 s/step, 6.9 GB peak memory |
| Loss | Training 1.10 → 0.17; validation 0.229 |

### Evaluation

- **Generation:** vLLM with the LoRA adapter applied at request time. All sampling settings are fixed in a single evaluation config, shared by every model.
- **Verifier:** Lean v4.9.0-rc1 with Mathlib commit `d1d1e4b72c6e009edd97cabe1d661b021fe8eeae`, the version the training proofs were verified with.
- **How attempts are checked:**
  1. Duplicate attempts are checked once.
  2. Empty proofs, `sorry`/`admit`, extra top-level commands and truncated outputs are rejected without running Lean.
  3. The remaining attempts for each problem are compiled together in one file, and errors are attributed to attempts by line number.
  4. Files that exceed the time limit (60 s + 10 s per proof) are split in half and checked again, down to single proofs (90 s).
- **Metrics:** pass@1 is the mean fraction of passing attempts. pass@8 is the fraction of problems with at least one passing attempt.

## Repository structure

```
notebooks/
  01-data-preparation.ipynb        Download, decontaminate and split data; upload to the Hub
  02-lean-verifier.ipynb           Install Lean + Mathlib; build and validate the verifier
  03-baseline-generation.ipynb     Base model: 8 samples per miniF2F problem (vLLM)
  04-baseline-verification.ipynb   Verify and score the base model
  05-training-smoke-test.ipynb     Short QLoRA / LoRA runs: memory, speed, resume, loss masking
  06-training-speed-check.ipynb    Throughput after comment removal; time budget
  07-qlora-training.ipynb          QLoRA rank-16 training run
  08-evaluation-generation.ipynb   Fine-tuned model: 8 samples per problem (vLLM + LoRA)
  09-evaluation-verification.ipynb Verify, score and compare with the baseline
configs/
  eval.yaml                        Evaluation settings
requirements.txt                   Library versions used
```

## Reproduction

The notebooks run in numerical order. Each one reads its inputs from the Hugging Face Hub and writes its outputs there, so consecutive steps can run on different machines.

| Notebooks | Hardware | Approximate time |
|---|---|---|
| 01, 02 | CPU (Kaggle or Colab) | 10–20 min each |
| 03, 08 | Colab T4 GPU | 3 h (base), 40 min (fine-tuned) |
| 04, 09 | CPU with ≥ 30 GB RAM (Kaggle recommended) | 20 min to 1 h |
| 05, 06 | Colab T4 GPU | 30–60 min each |
| 07 | Colab T4 GPU | about 3.2 h |

**Requirements**

- A Hugging Face access token with write permission, stored as the secret `HF_TOKEN` in Kaggle Secrets or Colab Secrets. Tokens are never written in the notebooks.
- Library versions as listed in `requirements.txt`. vLLM is installed by notebooks 03 and 08 in a separate virtual environment, because it pins its own PyTorch build.
- Lean and Mathlib, which notebooks 02, 04 and 09 install automatically with `elan` and `lake exe cache get`.

**Created on the Hub**

The notebooks create these repositories under the account of the token's owner:

- `<user>/lean-sft-data`: the processed training data and the miniF2F statements.
- `<user>/lean-sft-results`: the evaluation config, generations, verification results and scores.
- `<user>/qwen3-4b-lean-e1`: the adapter, with a checkpoint every 50 steps.

Long-running notebooks save progress to the Hub at regular intervals. Re-running a notebook after a disconnect resumes from the last saved state.

## Limitations

- **Single run.** The results come from one training run with one seed, so no variance estimate is available.
- **Few samples.** Only 8 samples per problem; most published results use pass@32 or more.
- **Exact-match decontamination.** It does not detect reformulated duplicates between Lean Workbook and miniF2F.
- **Short proofs.** Solved problems mostly need short proofs. The median passing proof is 4 lines and relies on `norm_num`, `linarith`, `omega` or `nlinarith`.
- **Base precision.** The adapter was trained against a 4-bit base and evaluated on the fp16 base.

## Acknowledgements

- **Qwen3:** Qwen Team, [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B).
- **Goedel-Prover:** Lin et al., 2025, [arXiv:2502.07640](https://arxiv.org/abs/2502.07640); training proofs.
- **Lean Workbook:** [internlm/Lean-Workbook](https://huggingface.co/datasets/internlm/Lean-Workbook).
- **miniF2F:** Zheng et al., 2021, [arXiv:2109.00110](https://arxiv.org/abs/2109.00110). Lean 4 version from [DeepSeek-Prover-V1.5](https://github.com/deepseek-ai/DeepSeek-Prover-V1.5).
- **QLoRA:** Dettmers et al., 2023, [arXiv:2305.14314](https://arxiv.org/abs/2305.14314).
- **LoRA:** Hu et al., 2021, [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).

## License

The code in this repository is released under the [MIT License](LICENSE). The base model, training data and benchmark are covered by their own licenses.
