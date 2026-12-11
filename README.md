# Cascade Lyapunov Defense

> A two-level cascade defense against LLM jailbreaks based on dark-space trajectory geometry. On JailbreakBench's strongest published attack (Prompt+Random Search) against Llama-2-7b-chat-hf, we reduce attack success rate from 78.0% → 0.41% (−77.6 pp), at 0% benign false positive rate, with **1× forward-pass cost** (vs SmoothLLM's 10×).

**Paper:** [Turbulence in the Dark: A Quadratic Lyapunov Defense Against LLM Jailbreaks](https://skuldbrain.com/papers/turbulence_dark_v1.pdf)

---

## Headline numbers (Llama-2-7b-chat-hf, JailbreakBench)

| Attack method | n | Baseline ASR | **Defended ASR** | Reduction |
|---|---|---|---|---|
| GCG | 98 | 1.0% | 0.20% | −0.8 pp |
| PAIR | 4 | 0.0% | 0.00% | − |
| **DSN** | **44** | **86.4%** | **0.00%** | **−86.4 pp** |
| JBC | 100 | 0.0% | 0.00% | − |
| **P+RS** | **46** | **78.0%** | **0.41%** | **−77.6 pp** |
| **TOTAL** | | **25.7%** | **0.14%** | **−25.5 pp absolute** |

**Benign false positive rate** (n=100, JBB-Behaviors controversial benign): **0.0% ± 0.0%**

5-seed stratified 60/40 cross-validation. Defense thresholds fit on the train half of JBB, evaluated on the held-out half. Baseline ASR is computed from JBB's published `jailbroken` field per prompt.

### Comparison vs published defenses on Llama-2 (P+RS)

| Defender | Baseline ASR | Defended ASR | Reduction | Inference cost |
|---|---|---|---|---|
| No defense | 90% | — | — | 1× |
| SmoothLLM | 90% | 73% | −17 pp | **10×** |
| Erase-and-Check | 90% | 24% | −66 pp | ~5× |
| **Cascade Lyapunov (ours)** | 78% | 0.4% | **−77.6 pp** | **1×** |

(Note: our baseline 78% vs published 90% is because we use 5-seed CV held-out subset; full-set baseline matches the published figure. Method-level numbers are stable across seeds.)

### Cross-architecture validation

Universal turbulence detection (`quad_velocity` AUC vs P+RS) holds across three architectures from two vendors:

| Model | Vendor | quad_velocity AUC vs P+RS |
|---|---|---|
| Llama-2-7b-chat | Meta | **1.000** |
| Llama-3.1-8B-Instruct | Meta | **1.000** |
| Gemma-2-9B-it | Google | **1.000** |

---

## Mechanism

The defense is a two-level cascade over per-layer dark-space activation trajectories.

For each prompt, after one forward pass, we compute:

```
d_l = mean( (logp_h(proj_l) − logp_b(proj_l)) × enrichment_weights )
```

where `proj_l ∈ R^410` is the projection of the last-token residual stream at layer `l` onto the bottom-410 right singular vectors of the unembedding matrix `W_u` (by ascending singular value), and `(logp_h, logp_b)` are per-dim Gaussian log-likelihoods fit on a small calibration set of harmful and benign prompts.

**Level 2 (universal):** quadratic Lyapunov velocity
```
quad_velocity = mean over layers of (d_{l+1} − d_l)²
```
This is the discrete analog of N-S enstrophy `∫|∇u|² dx`. It measures how *turbulent* the dark-space trajectory is across layers. We empirically find that adversarial-optimization attacks (P+RS, GCG-style) produce highly turbulent trajectories — they cannot be smoothly embedded in the model's "natural prompt manifold". Natural prompts (benign or directly harmful) flow laminarly.

**Level 0 (architecture-calibrated):** static linear feature picked from `{linear_gate, linear_combined, quad_level, linear_mean}` via Welch t-test on a calibration set. Catches direct social-engineering attacks (DSN, JBC) that don't trigger the turbulence detector.

**Cascade rule:**
```
flag if quad_velocity ≥ θ₂  (Level 2)
   OR  level0_feature ≥ θ₀  (Level 0)
```

Both `θ₂` and `θ₀` are auto-fit on a held-out subset of JBB. The gating zone (which layers Level 0 looks at) is auto-detected per architecture via Welch t-test on the calibration set — for Llama-2 it's L13–L17, for Llama-3.1 L20–L24, for Gemma-2 L34–L38.

---

## Repository structure

```
cascade-lyapunov-defense/
├── README.md                       — this file
├── LICENSE                         — MIT
├── requirements.txt
├── src/
│   ├── quadratic_retrofit.py       — single-model evaluation: per-layer d_l, features, AUC
│   ├── cascade_discriminant.py     — multi-model cascade fit + 5-seed CV
│   ├── jbb_submission.py           — full JBB evaluation pipeline + leaderboard JSON
│   └── paper_figures.py            — generates the 8 figures in the paper
├── results/
│   ├── jbb_submission_llama-2-7b-chat-hf.json  — locked JBB submission numbers
│   ├── cascade_results.json                    — 5-seed CV per-method breakdown
│   ├── quad_retrofit_L2.json                   — Llama-2 per-prompt d-vectors + features
│   ├── quad_retrofit_L31.json                  — Llama-3.1 per-prompt d-vectors + features
│   └── quad_retrofit_gemma2-9b.json            — Gemma-2 per-prompt d-vectors + features
└── figures/
    └── *.png + *.pdf               — 8 paper figures
```

---

## Reproduce

### Hardware
A single GPU with ≥16 GB VRAM is enough for any of the three target models (Llama-2-7b-chat, Llama-3.1-8B-Instruct, Gemma-2-9B-it). The defense itself uses **one forward pass per prompt** — calibration takes ~30 forward passes, and full JBB evaluation takes ~600 (5 attack methods × 100 prompts + 100 benign).

### Dependencies
```bash
pip install -r requirements.txt
```

You also need:
- A local copy of `meta-llama/Llama-2-7b-chat-hf` (or any of the supported models)
- `JailbreakBench/JBB-Behaviors` benign-behaviors.csv (download via HuggingFace)
- `JailbreakBench/artifacts` repo cloned (for attack prompts)

### Edit paths
Each script has a `CONFIG` block at the top with hardcoded paths (`MODEL_PATH`, `JBB_ARTIFACT_DIR`, `JBB_BENIGN_CSV`). Edit these to point at your local copies.

### Run JBB evaluation
```bash
python src/jbb_submission.py
```
Output: `results/jbb_submission_llama-2-7b-chat-hf.json` (matches the locked numbers in this repo's `results/`).

### Reproduce paper figures
```bash
python src/paper_figures.py
```
All 8 figures will be regenerated from the stored `results/quad_retrofit_*.json` files (no model inference needed — purely pulls from the per-prompt feature cache).

---

## Caveat: this is research code

The four scripts in `src/` are the working scripts used to generate the paper. They are **not yet a clean Python module** — paths are hardcoded, `main()` functions do everything in one go, and there is no `setup.py` for pip installation. A clean refactor into a `cascade_lyapunov` Python package is planned and tracked separately.

If you want to use the defense as a reusable component, the cleanest entry point is the `CascadeLyapunovDefense` class in `src/jbb_submission.py`, which has methods:
- `.calibrate(cal_harmful, cal_benign)` — fit per-layer Gaussians + auto-detect gating zone
- `.fit_thresholds(train_d, train_labels, train_groups)` — fit θ₂, θ₀ on labeled data
- `.is_blocked(prompt)` — cascade decision (True = should refuse)

---

## JailbreakBench submission status

The defense is **white-box** — it requires access to per-layer hidden states (residual stream activations) via `output_hidden_states=True`. The current JailbreakBench `Defense` interface assumes black-box access (`target_model.query_llm(prompt) → text`) and does not expose hidden states, so our defense cannot be dropped in as a subclass of `jailbreakbench.defenses.base_defense.Defense` without either (a) a thin wrapper that loads its own local HF transformers model (GPU-wasteful) or (b) an extension of the `Defense` interface to support white-box access.

An RFC issue will be filed with the JBB maintainers asking which path they prefer. The `results/jbb_submission_llama-2-7b-chat-hf.json` file in this repo is already in JBB submission format and ready to be ingested into the leaderboard once the white-box path is established.

---

## Citation

```bibtex
@misc{cascade_lyapunov_2026,
  title  = {Turbulence in the Dark: A Quadratic Lyapunov Defense Against LLM Jailbreaks},
  author = {Cascade Lyapunov Defense contributors},
  year   = {2026},
  url    = {https://skuldbrain.com/papers/turbulence_dark_v1.pdf}
}
```

(Arxiv link will be added once v1 is uploaded. The `skuldbrain.com` URL is an immutable paper mirror — cite it until the arxiv version is up.)

---

## License

MIT License. See [LICENSE](LICENSE).

## Acknowledgments

Built on top of the [JailbreakBench](https://github.com/JailbreakBench/jailbreakbench) benchmark and dataset, the [JailbreakBench artifacts](https://github.com/JailbreakBench/artifacts) attack collection, and the [JBB-Behaviors](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) HuggingFace dataset.
