# Black-box Adversarial Defense for Medical Image Classification

**Pipeline:** `input → ZIP purification → trainable denoiser → black-box classifier → conformal prediction set`

This README teaches you how to **finish your incomplete codebase** by using an LLM, and how to run, verify and evaluate the finished system.

---

## 1. What you are building

| Component | Trainable | Needs classifier gradients | Purpose |
|---|---|---|---|
| **ZIP** (linear operator `A` + pretrained diffusion model) | No (zero-shot) | No | Destroys trigger patterns, then restores semantics |
| **Denoiser `D_θ`** | **Yes (only this)** | No (uses GES instead) | Refines ZIP output so the classifier predicts correctly |
| **Classifier `f`** | No, frozen | **Not available (black box)** | Outputs probabilities only |
| **Surrogate classifier** | Yes (pre-trained separately) | Yes (white-box proxy) | Supplies the *guiding* gradient for GES |
| **Conformal predictor** | No (only a threshold `q̂`) | No | Outputs a prediction *set* with a coverage guarantee |

**The key trick.** You can't backpropagate through `f`, so the gradient is split with the chain rule:

```
∂L/∂θ = (∂L/∂f · ∂f/∂x_purified)  ·  (∂x_purified/∂θ)
        └── estimated by GES ──┘      └── normal autograd ──┘
```

GES perturbs the **image** `x_purified`, not the hundreds of millions of denoiser weights. That keeps the estimator variance (which scales as `O(d/P)`) manageable.

---

## 2. Files in this package

| File | What it is |
|---|---|
| `README.md` | This guide |
| `METHOD_SPEC.md` | Clean, self-contained method spec (equations, algorithms, defaults). **Replaces the LaTeX source; do not give the `.tex` to the LLM** |
| `LLM_BRIEF.md` | Rules and phases the LLM follows to audit and complete your code |
| `LLM_PROMPT.txt` | Short prompt you paste into your LLM to start |

You also need your own incomplete code folder.

---

## 3. Prerequisites

- Python 3.10+, PyTorch with CUDA (GES needs many classifier queries per step)
- A GPU. A free Kaggle or Colab GPU is enough for a small-scale run.
- A **pretrained diffusion model checkpoint** for ZIP (e.g. a DDPM/guided-diffusion checkpoint). If the official ZIP repository is available, give your LLM that code as a reference rather than letting it guess the sampler.
- A medical dataset split into **train / calibration / test** (calibration must be disjoint from the others), for example Alzheimer MRI, chest cancer CT, or kidney cancer CT.
- A **black-box classifier checkpoint** you treat as untouchable, plus a **surrogate classifier** (same family, trained by you on the train split).

Suggested install:

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision numpy scipy pyyaml tqdm pytest scikit-image pillow
```

---

## 4. How to complete the code with your LLM (step by step)

### Step 1: Prepare the context

Put these in one folder your LLM can read:

```
project/
├── METHOD_SPEC.md         # from this package (replaces the paper's .tex)
├── LLM_BRIEF.md           # from this package
└── <your existing code>/  # whatever you already have
```

Then paste the contents of `LLM_PROMPT.txt` into your LLM. If you use a chat LLM instead of a coding agent, paste `METHOD_SPEC.md`, then `LLM_BRIEF.md`, then the code files (or a directory tree plus the key files), then the prompt.

### Step 2: Run the audit first

Paste `LLM_BRIEF.md` and let the LLM do **Phase 0 only**. It must produce `AUDIT.md`: what exists, what is missing, what is buggy.

**Read the audit yourself.** Check that:
- It correctly identified what you already have.
- It found real bugs (especially any gradient flowing through the classifier).
- The plan is ordered by dependency.

Correct it if it is wrong, then say: *"Audit confirmed. Continue with Phase 1."*

### Step 3: Go one phase at a time

| Phase | Builds | You verify before continuing |
|---|---|---|
| 1 | Config, data loaders, attack, `BlackBoxClassifier` | Splits don't overlap; wrapper never returns `requires_grad` tensors |
| 2 | ZIP purifier | Clean images barely change (PSNR/SSIM); triggers are suppressed |
| 3 | Denoiser + GES | **Gradient check passes** (see §5) |
| 4 | Training loop (Algorithm 2) | Overfit-16-samples test passes |
| 5 | Conformal prediction | Coverage lands in `[1−α, 1−α+1/(n+1)]` |
| 6 | Inference + evaluation | Metrics table makes sense |
| 7 | Docs, smoke test | One command runs end to end on tiny data |

After each phase say **"continue"** only when the tests pass. Do not let the LLM batch several phases together; bugs in GES compound silently.

### Step 4: Review the decisions

The paper is ambiguous in several places. `METHOD_SPEC.md` (Section 7, D1 to D9) fixes defaults, and the LLM records them in `DECISIONS.md`:

1. **Surrogate gradient source:** a surrogate classifier (the paper never says).
2. **ZIP in the loop:** run once and cache, since it is slow and has no parameters.
3. **Loss:** cross-entropy against `y`. (Section 3.1 of the paper writes a loss against `x_clean`, which is inconsistent with Algorithm 2.)
4. **Training data:** clean and attacked mixed.
5. **Calibration:** done on attacked data (interpreting `X = X + ε` in Algorithm 3).
6. **Typos fixed:** `√â_t → √ᾱ_t`, `Aᵀ → A†`, set condition `< q̂ → ≤ q̂`.

If your paper's intention differs, edit the table in `METHOD_SPEC.md` **before** you start.

---

## 5. The tests that matter most

### 5.1 GES gradient check (Phase 3)

This is the most valuable test in the project. On a small white-box toy classifier where the true gradient is known, compare the GES estimate with it:

```
cosine_similarity(g_GES, g_true)  should rise as P grows (4 → 16 → 64)
and be higher with guided subspace (α < 1) than with plain ES (α = 1)
```

If the cosine similarity is ~0 or negative, common causes are:
- The `L⁺ − L⁻` difference is not indexed per sample `i`.
- Sign error in the update (`x ← x − ηg`).
- `ε` not drawn from `N(0, σ²Σ)` (for example, missing the `σ` factor, or `Σ` built with wrong scaling).
- The subspace `U` is not orthonormal (apply QR).
- `g_x` not reshaped to the image shape before the vector-Jacobian product.
- Surrogate gradient taken from the wrong tensor (it must be w.r.t. `x_purified`, not the input `x`).

### 5.2 Black-box guarantee

Search your codebase to confirm nothing calls `.backward()` through `f`, and that the classifier is queried only via the wrapper under `torch.no_grad()`. If the defense cheats, your results aren't black-box results.

### 5.3 Conformal calibration

Condition: `n > (1 − α) / α`. For `α = 0.1` you need at least 10 calibration samples; in practice use hundreds to thousands so the guarantee is meaningful. The calibration set must be **disjoint** from training and test.

---

## 6. Suggested repository layout

Your LLM should adapt to your existing names. This is only a reference:

```
project/
├── configs/default.yaml
├── src/
│   ├── data.py               # loaders, train/calib/test splits
│   ├── attacks.py            # x_p = x0 + p
│   ├── classifier.py         # BlackBoxClassifier (no-grad, query counter) + surrogate
│   ├── zip_purifier.py       # A, A†, rectified diffusion reverse process
│   ├── denoiser.py           # D_θ
│   ├── ges.py                # Guided Evolutionary Strategies
│   ├── train_denoiser.py     # Algorithm 2
│   ├── conformal.py          # calibration + prediction sets
│   ├── infer.py
│   └── evaluate.py
├── tests/
├── results/
├── DECISIONS.md
├── AUDIT.md
└── requirements.txt
```

---

## 7. Running the finished system

Command names depend on what your LLM builds; expect something like:

```bash
# 0. smoke test on tiny data (should finish in minutes)
python -m src.train_denoiser --config configs/default.yaml --smoke

# 1. cache ZIP outputs (slow, run once)
python -m src.zip_purifier --config configs/default.yaml --cache

# 2. train the denoiser with GES
python -m src.train_denoiser --config configs/default.yaml

# 3. calibrate the conformal threshold
python -m src.conformal --config configs/default.yaml --calibrate

# 4. evaluate (clean + attacked, with and without defense)
python -m src.evaluate --config configs/default.yaml

# 5. predict on a single image
python -m src.infer --image path/to/scan.png --ckpt checkpoints/denoiser.pt
```

### Key hyperparameters (starting points; tune them)

| Name | Meaning | Starting value |
|---|---|---|
| `P` | GES noise samples per image (queries ≈ `1 + 2P`) | 16 to 64 |
| `sigma` | GES perturbation scale | 0.01 to 0.1 (in [0,1] pixel scale) |
| `alpha_ges` | 1 = plain ES, smaller = more guided | 0.5 |
| `k` | Subspace size (recent surrogate gradients) | 4 to 16 |
| `beta` | GES scale factor | 1.0 |
| `lr` | Denoiser learning rate | 1e-4 |
| `alpha_conf` | Conformal miscoverage (target coverage = 1 − α) | 0.1 |

---

## 8. What to report

For **clean** and **attacked** test sets, with and without the defense:

- Top-1 accuracy and attack success rate
- Conformal **empirical coverage** (should be ≥ 1 − α) and **average set size** (smaller is better)
- PSNR / SSIM between purified and original images (diagnostic fidelity)
- Total classifier **queries** (the cost of being black-box)

A good sign is: attacked accuracy rises a lot after defense, clean accuracy barely drops, coverage ≥ 1 − α, and the average set size stays near 1 to 2 classes.

---

## 9. Troubleshooting

| Symptom | Likely cause |
|---|---|
| Loss does not decrease | GES gradient wrong (run the gradient check); `sigma` too small (loss differences are below noise) or too large (outside the local linear regime) |
| Loss decreases but accuracy does not | Denoiser is learning to reduce loss on the cached ZIP outputs only; check the clean/attacked mix and whether the same images are in train and test |
| Purified images look blurry | Denoiser over-smoothing; add a small reconstruction weight (`--recon_weight`) as an ablation |
| Coverage below `1 − α` | Calibration and test distributions differ (for example, calibrated on clean data but tested under attack); or calibration set overlaps the training set |
| Prediction sets are huge | Classifier is poorly calibrated after defense; train longer, or increase `n` |
| Training too slow | Cache ZIP outputs; reduce `P`; use a smaller denoiser; lower image resolution |
| Out of memory in ZIP | Run it in small batches under `no_grad` and move results to CPU |

---

## 10. Known issues in the methodology text (fix these in the paper too)

1. Conformal "Case 1" algebra: `(n+1)(1−α) > 0` gives `n > −1`, not `n > 1`. The conclusion holds; the derivation is wrong.
2. Case 2 drops the ceiling; the strict requirement is `⌈(n+1)(1−α)⌉ ≤ n`.
3. The "ZIP is not plausible because SGD is inapplicable" sentence is confusing: ZIP needs no training. The real problem is training the *denoiser* without classifier gradients.
4. Notation drifts: `x / x₀ / x_P / x_p`, `A† / Aᵀ`, `n / d`, `√â_t`.
5. Algorithm 2 never says where the surrogate gradient comes from, and indexes `L⁺ − L⁻` without `i`.
6. The loss in Section 3.1 (against `x_clean`) disagrees with Algorithm 2 (against label `y`).

---

## 11. References

- Shi et al., *Black-box Backdoor Defense via Zero-shot Image Purification* (ZIP), NeurIPS 2023
- Maheswaranathan et al., *Guided Evolutionary Strategies*, ICML 2019
- Ho et al., *Denoising Diffusion Probabilistic Models*, NeurIPS 2020
- Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*, 2021

---

## 12. Clean `src/` pipeline

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run the tiny smoke tests:

```powershell
python -m pytest -q tests/test_phase1.py tests/test_phase2.py tests/test_phase3.py tests/test_phase4.py tests/test_phase5.py tests/test_phase6.py tests/test_smoke.py
```

The clean package is under [src/](/D:/EA_BlackBoxDefense/src). Its EDM ZIP loaders use:

- Kidney: `trained_models/medical-diffusion/kidney-cancer/network-snapshot-001802.pkl`
- Chest: `trained_models/medical-diffusion/chest-cancer/network-snapshot-001903.pkl`

Real training requires the separate black-box classifier checkpoint and surrogate checkpoint. These paths are not invented; callers must supply them through the training entry point and wrapper.
