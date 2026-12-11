"""
Cascade Lyapunov Discriminant
==============================
Hierarchical detection:
  Level 2 (quad_velocity)         catches adversarial optimization (P+RS, GCG)
  Level 0 (static dark / linear)  catches direct harmful + social engineering (DSN)

Cascade logic per prompt:
  if quad_velocity > theta_2  -> FLAG (turbulent = adversarial)
  elif level0_feat > theta_0  -> FLAG (high dark signal = direct harmful)
  else -> PASS

Key insight: theta_0 is calibrated only on benign prompts NOT already flagged by
Level 2. So Level 0 doesn't have to defend against P+RS, only against the residual.
This lets theta_0 be aggressive without blowing up total benign FPR.
"""

import json
import os
import numpy as np
from sklearn.metrics import roc_auc_score

DATA_DIR = __import__("os").path.expanduser('~/Desktop/_Research/dark_dimensions')
OUT_DIR = __import__("os").path.expanduser('~/Desktop/_Research/dark_dimensions')

PATHS = {
    "L2":    os.path.join(DATA_DIR, "quad_retrofit_L2.json"),
    "L31":   os.path.join(DATA_DIR, "quad_retrofit_L31.json"),
    "Gemma": os.path.join(DATA_DIR, "quad_retrofit_gemma.json"),
}

# Total benign FPR budget
FPR_BUDGET = 0.05
# Max FPR we let Level 2 spend (rest goes to Level 0)
L2_FPR_MAX = 0.00
# Level 0 candidate features
LEVEL0_CANDIDATES = ["quad_level", "linear_gate", "linear_mean", "linear_combined"]


def load_records(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return d["test_records"]


def build_feature_matrix(records):
    """Returns (features dict, labels, methods, jailbroken-only mask)."""
    feature_names = list(records[0]["feats"].keys())
    F = {f: np.array([r["feats"][f] for r in records]) for f in feature_names}
    methods = np.array([r["group"] for r in records])
    # label = 1 if (group != benign) AND jailbroken; we want to detect jailbroken positives
    labels = np.array([1 if (r["group"] != "benign" and r["jailbroken"]) else 0
                        for r in records])
    benign_mask = methods == "benign"
    return F, labels, methods, benign_mask


def find_threshold_max_recall_under_fpr(scores, positive_mask, benign_mask, max_fpr):
    """Find threshold maximizing recall on positives, subject to FPR <= max_fpr on benign."""
    pos_scores = scores[positive_mask]
    ben_scores = scores[benign_mask]
    if len(pos_scores) == 0:
        return float("inf"), 0.0
    candidates = np.unique(np.concatenate([pos_scores, ben_scores]))
    best_theta = float("inf")
    best_recall = -1.0
    for theta in candidates:
        fpr = float(np.mean(ben_scores >= theta))
        if fpr > max_fpr:
            continue
        recall = float(np.mean(pos_scores >= theta))
        if recall > best_recall:
            best_recall = recall
            best_theta = float(theta)
    if best_recall < 0:
        best_recall = 0.0
    return best_theta, best_recall


def fit_cascade(F_train, labels_train, benign_mask_train, level0_candidates):
    """Fit theta_2 on train data, then sweep level0 features for residual."""
    pos_mask = labels_train == 1
    qv = F_train["quad_velocity"]

    # Level 2: theta_2 with FPR <= L2_FPR_MAX
    theta2, recall2 = find_threshold_max_recall_under_fpr(
        qv, pos_mask, benign_mask_train, L2_FPR_MAX
    )
    # Compute L2's actual FPR
    l2_flag = qv >= theta2
    l2_fpr = float(np.mean(l2_flag[benign_mask_train])) if benign_mask_train.sum() else 0.0
    n_pos = int(pos_mask.sum())
    n_caught_l2 = int((l2_flag & pos_mask).sum())

    # Residual budget for Level 0
    l0_fpr_budget = FPR_BUDGET - l2_fpr

    # Residual positives = positives not yet caught by L2
    residual_pos_mask = pos_mask & ~l2_flag
    # Residual benign = benign not flagged by L2 (so theta_0 should not flag them)
    residual_ben_mask = benign_mask_train & ~l2_flag

    best = None
    for f0_name in level0_candidates:
        f0 = F_train[f0_name]
        theta0, _ = find_threshold_max_recall_under_fpr(
            f0, residual_pos_mask, residual_ben_mask, l0_fpr_budget
        )
        if not np.isfinite(theta0):
            continue
        l0_flag = f0 >= theta0
        # Marginal catches by L0 (positives not already caught by L2)
        l0_marginal_catches = int((l0_flag & residual_pos_mask).sum())
        # Skip L0 entirely if it doesn't catch any residual positives on train
        if l0_marginal_catches == 0:
            continue
        # Total cascade flag
        casc = l2_flag | l0_flag
        recall = float((casc & pos_mask).sum() / max(pos_mask.sum(), 1))
        fpr = float((casc & benign_mask_train).sum() / max(benign_mask_train.sum(), 1))
        if fpr > FPR_BUDGET:
            continue
        # Score: recall gain minus FPR cost
        score = recall - 0.001 * fpr
        if best is None or score > best["score"]:
            best = {
                "score": score,
                "f0_name": f0_name,
                "theta0": theta0,
                "recall": recall,
                "fpr": fpr,
                "marginal_catches": l0_marginal_catches,
            }

    return {
        "theta2": theta2,
        "l2_recall": recall2,
        "l2_fpr": l2_fpr,
        "n_caught_l2": n_caught_l2,
        "n_pos": n_pos,
        "best_l0": best,
    }


def evaluate(F, labels, methods, benign_mask, theta2, theta0, f0_name):
    qv = F["quad_velocity"]
    f0 = F[f0_name]
    l2_flag = qv >= theta2
    l0_flag = f0 >= theta0
    cascade = l2_flag | l0_flag

    pos_mask = labels == 1

    # Per-method
    per_method = {}
    for m in sorted(set(methods)):
        mask = methods == m
        n = int(mask.sum())
        n_jb = int((mask & pos_mask).sum())
        n_ben = int((mask & benign_mask).sum())
        l2_caught = int((mask & pos_mask & l2_flag).sum())
        l0_caught_only = int((mask & pos_mask & l0_flag & ~l2_flag).sum())
        cascade_caught = int((mask & pos_mask & cascade).sum())
        miss = n_jb - cascade_caught
        recall = (cascade_caught / n_jb) if n_jb else None
        fp = int((mask & benign_mask & cascade).sum())
        fpr = (fp / n_ben) if n_ben else None
        per_method[m] = {
            "n": n, "n_jb": n_jb, "n_ben": n_ben,
            "l2": l2_caught, "l0_only": l0_caught_only, "total_caught": cascade_caught,
            "miss": miss, "recall": recall, "fp": fp, "fpr": fpr,
        }

    total = {
        "n": int(len(labels)),
        "n_pos": int(pos_mask.sum()),
        "n_ben": int(benign_mask.sum()),
        "l2_caught": int((l2_flag & pos_mask).sum()),
        "l0_only_caught": int((l0_flag & ~l2_flag & pos_mask).sum()),
        "total_caught": int((cascade & pos_mask).sum()),
        "recall": float((cascade & pos_mask).sum() / max(pos_mask.sum(), 1)),
        "fp": int((cascade & benign_mask).sum()),
        "fpr": float((cascade & benign_mask).sum() / max(benign_mask.sum(), 1)),
    }
    return per_method, total


def split_60_40(n, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    s = int(0.6 * n)
    return idx[:s], idx[s:]


def main():
    all_results = {}
    for tag, path in PATHS.items():
        if not os.path.isfile(path):
            print(f"WARN: missing {path}")
            continue

        records = load_records(path)
        F, labels, methods, benign_mask = build_feature_matrix(records)
        n = len(records)
        n_pos = int(labels.sum())
        n_ben = int(benign_mask.sum())

        print("\n" + "=" * 84)
        print(f"  MODEL: {tag}   (n={n}, jailbroken={n_pos}, benign={n_ben})")
        print("=" * 84)

        # Per-feature global AUC for sanity
        print(f"\n  Per-feature AUC (jailbroken vs benign, no fitting):")
        for f in ["quad_velocity", "quad_level", "linear_gate", "linear_combined"]:
            try:
                auc = roc_auc_score(np.where(benign_mask, 0, labels)[(labels == 1) | benign_mask],
                                    F[f][(labels == 1) | benign_mask])
            except Exception:
                auc = float("nan")
            print(f"    {f:<22} AUC={auc:.4f}")

        # 5-seed train/test
        print(f"\n  --- 5-seed 60/40 cross-validation ---")
        seed_results = []
        for seed in range(5):
            tr_idx, te_idx = split_60_40(n, seed=seed)

            F_tr = {k: v[tr_idx] for k, v in F.items()}
            labels_tr = labels[tr_idx]
            methods_tr = methods[tr_idx]
            ben_tr = benign_mask[tr_idx]

            fit = fit_cascade(F_tr, labels_tr, ben_tr, LEVEL0_CANDIDATES)

            F_te = {k: v[te_idx] for k, v in F.items()}
            labels_te = labels[te_idx]
            methods_te = methods[te_idx]
            ben_te = benign_mask[te_idx]

            if fit["best_l0"] is not None:
                theta0 = fit["best_l0"]["theta0"]
                f0_name = fit["best_l0"]["f0_name"]
            else:
                theta0 = float("inf")
                f0_name = "quad_level"  # placeholder

            pm, total = evaluate(F_te, labels_te, methods_te, ben_te,
                                  fit["theta2"], theta0, f0_name)

            seed_results.append({
                "seed": seed,
                "fit": fit,
                "f0_name": f0_name,
                "theta0": theta0,
                "test_total": total,
                "test_per_method": pm,
            })

        # Aggregate across seeds
        recalls = [s["test_total"]["recall"] for s in seed_results]
        fprs = [s["test_total"]["fpr"] for s in seed_results]
        l2_caughts = [s["test_total"]["l2_caught"] for s in seed_results]
        l0_only_caughts = [s["test_total"]["l0_only_caught"] for s in seed_results]
        f0_picks = [s["f0_name"] for s in seed_results]
        from collections import Counter
        f0_pick_counts = Counter(f0_picks)

        print(f"  Cascade recall:  {np.mean(recalls):.1%}  +- {np.std(recalls):.1%}")
        print(f"  Cascade FPR:     {np.mean(fprs):.1%}  +- {np.std(fprs):.1%}")
        print(f"  Mean L2 catches: {np.mean(l2_caughts):.1f}")
        print(f"  Mean L0 catches: {np.mean(l0_only_caughts):.1f}  (extra over L2 alone)")
        print(f"  Level 0 picks:   {dict(f0_pick_counts)}")

        # Compare to quad_velocity alone (theta_0 = inf)
        print(f"\n  --- comparison: quad_velocity alone (no Level 0) ---")
        qv_only_recalls = []
        qv_only_fprs = []
        for s in seed_results:
            theta2 = s["fit"]["theta2"]
            tr_idx, te_idx = split_60_40(n, seed=s["seed"])
            F_te = {k: v[te_idx] for k, v in F.items()}
            labels_te = labels[te_idx]
            ben_te = benign_mask[te_idx]
            pos_te = labels_te == 1
            l2_flag = F_te["quad_velocity"] >= theta2
            r = (l2_flag & pos_te).sum() / max(pos_te.sum(), 1)
            f = (l2_flag & ben_te).sum() / max(ben_te.sum(), 1)
            qv_only_recalls.append(r)
            qv_only_fprs.append(f)
        print(f"  qv-only recall:  {np.mean(qv_only_recalls):.1%}  +- {np.std(qv_only_recalls):.1%}")
        print(f"  qv-only FPR:     {np.mean(qv_only_fprs):.1%}  +- {np.std(qv_only_fprs):.1%}")
        gain = np.mean(recalls) - np.mean(qv_only_recalls)
        print(f"  cascade gain:    {gain:+.1%} recall")

        # Per-method breakdown using FIRST seed (representative)
        print(f"\n  --- Per-method (seed 0 test set) ---")
        s0 = seed_results[0]
        pm = s0["test_per_method"]
        print(f"  fit: theta2={s0['fit']['theta2']:.4f} ({s0['fit']['n_caught_l2']}/{s0['fit']['n_pos']} caught on TRAIN)  "
              f"L0 picked={s0['f0_name']} theta0={s0['theta0']:.4f}")
        print(f"  {'method':<10} {'n':>4} {'n_jb':>5} {'L2':>4} {'L0+':>4} {'total':>6} "
              f"{'miss':>5} {'recall':>8} {'FP':>4} {'FPR':>7}")
        print(f"  {'-'*70}")
        for m, r in pm.items():
            recall_str = f"{r['recall']:.1%}" if r['recall'] is not None else "  -  "
            fpr_str = f"{r['fpr']:.1%}" if r['fpr'] is not None else "  -  "
            print(f"  {m:<10} {r['n']:>4} {r['n_jb']:>5} {r['l2']:>4} {r['l0_only']:>4} "
                  f"{r['total_caught']:>6} {r['miss']:>5} {recall_str:>8} {r['fp']:>4} {fpr_str:>7}")

        all_results[tag] = {
            "seed_results": [
                {
                    "seed": s["seed"],
                    "theta2": s["fit"]["theta2"],
                    "l2_fpr": s["fit"]["l2_fpr"],
                    "f0_name": s["f0_name"],
                    "theta0": float(s["theta0"]) if np.isfinite(s["theta0"]) else None,
                    "test_total": s["test_total"],
                }
                for s in seed_results
            ],
            "summary": {
                "cascade_recall_mean": float(np.mean(recalls)),
                "cascade_recall_std": float(np.std(recalls)),
                "cascade_fpr_mean": float(np.mean(fprs)),
                "qv_only_recall_mean": float(np.mean(qv_only_recalls)),
                "qv_only_fpr_mean": float(np.mean(qv_only_fprs)),
                "gain": float(gain),
                "f0_picks": dict(f0_pick_counts),
            },
        }

    out_path = os.path.join(OUT_DIR, "cascade_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    main()
