"""Does the recognizer's confusion matrix carry a confusability signal for the quiz? (#51)

The quiz picks distractors from a ``target -> {other: weight}`` similarity. Two builders
exist: the pose-shape proxy (:func:`kodokan.flashcards.build_confusability`, mean pooled
descriptors) and the model's own leave-one-clip-out confusions
(:func:`kodokan.flashcards.build_model_confusability`). This script measures the second
on the data already on disk, under the harness of #7 (leave-one-clip-out, the techniques
held in at least two clips, :func:`kodokan.recognize.held_out_learnable`):

- **top-1** of the arm, with a cluster-bootstrap interval over clips, beside the no-signal
  level (the chance level under the same hold-out);
- **agreement with the pose proxy**: the Spearman correlation between the model's and the
  proxy's similarity over every pair of techniques, and the share of the model's confusion
  mass that falls on each technique's three nearest techniques by pose;
- a **permutation null** for both: the technique labels are shuffled across clips (each
  technique keeps its number of clips) and the model rebuilt. A model whose confusions
  are noise agrees with the proxy no better than its shuffled copies do.

Usage::

    PYTHONPATH=<repo> nice python examples/eval_confusability.py --n-perm 19 --markdown

Data already on disk only (``KODOKAN_DATA_DIR`` or ``~/kodokan_data``); nothing is
downloaded or written. Prints one JSON row per arm, and a markdown table on stderr.
"""

import argparse
import json
import sys
import time
import warnings

import numpy as np
from scipy.stats import spearmanr

from kodokan.flashcards import build_catalog, build_confusability, catalog_descriptors
from kodokan.recognize import (
    classification_metrics,
    held_out_learnable,
    loo_pooled_predict,
    no_signal_level,
    similarity_from_confusion,
)

#: name -> (lda_shrinkage, mirror): the plain arm and the best cross-source arm of #7
ARMS = {"base": (None, False), "shrink_mirror": ("auto", True)}


def _pairs(keys):
    return [(a, b) for i, a in enumerate(keys) for b in keys[i + 1 :]]


def agreement(model_sim: dict, pose_sim: dict, keys, *, top: int = 3) -> dict:
    """Spearman over technique pairs, and the model's confusion mass on pose neighbours.

    ``model_sim`` is symmetric with missing pairs meaning 0; ``pose_sim`` covers every
    pair of ``keys``. ``mass_on_pose_top`` is the share of all of the model's off-diagonal
    similarity that lands on each technique's ``top`` nearest by pose (``None`` when the
    model confuses nothing).
    """
    pairs = _pairs(keys)
    m = [model_sim.get(a, {}).get(b, 0.0) for a, b in pairs]
    p = [pose_sim[a][b] for a, b in pairs]
    rho = float(spearmanr(m, p).statistic) if np.ptp(m) > 0 else float("nan")
    on_top = total = 0.0
    for a in keys:
        nearest = sorted((o for o in keys if o != a), key=lambda o: -pose_sim[a][o])[
            :top
        ]
        row = model_sim.get(a, {})
        total += sum(row.values())
        on_top += sum(row.get(o, 0.0) for o in nearest)
    return {
        "spearman": rho,
        "mass_on_pose_top": on_top / total if total else None,
        "top": top,
    }


def _shuffled(y, groups, rng):
    """The labels with whole clips' techniques permuted (each technique keeps its clip count)."""
    clips = list(dict.fromkeys(groups.tolist()))
    label_of = {g: y[groups == g][0] for g in clips}
    perm = rng.permutation([label_of[g] for g in clips])
    new = dict(zip(clips, perm))
    return np.array([new[g] for g in groups.tolist()])


def run_arm(name, X, X_mirror, y, groups, pose_sim, keys, *, n_perm, n_boot, seed, k):
    shrinkage, mirror = ARMS[name]

    def predict(labels):
        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore"
            )  # a fold's kNN fallback; counted in #7's harness
            return loo_pooled_predict(
                X,
                labels,
                groups=groups,
                X_aug=X_mirror if mirror else None,
                lda_shrinkage=shrinkage,
                k=k,
            )

    t0 = time.time()
    pred = predict(y)
    m = classification_metrics(y, pred, n_boot=n_boot, groups=groups, seed=seed)
    observed = agreement(similarity_from_confusion(y, pred), pose_sim, keys)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        ys = _shuffled(y, groups, rng)
        null.append(
            agreement(similarity_from_confusion(ys, predict(ys)), pose_sim, keys)
        )

    def p_value(stat):
        obs = observed[stat]
        vals = [r[stat] for r in null if r[stat] is not None and not np.isnan(r[stat])]
        if obs is None or np.isnan(obs) or not vals:
            return None
        return (1 + sum(v >= obs for v in vals)) / (1 + len(vals))

    def null_summary(stat):
        vals = [r[stat] for r in null if r[stat] is not None and not np.isnan(r[stat])]
        return (
            [round(float(np.median(vals)), 4), round(float(max(vals)), 4)]
            if vals
            else None
        )

    return {
        "arm": name,
        "lda_shrinkage": shrinkage,
        "mirror": mirror,
        "n_demos": int(len(y)),
        "n_techniques": len(keys),
        "n_clips": int(len(set(groups.tolist()))),
        "top1": m["top1"],
        "top1_ci95": m.get("top1_ci"),
        "no_signal_level": round(no_signal_level(y, groups), 4),
        "spearman_with_pose": round(observed["spearman"], 4),
        "spearman_null_median_max": null_summary("spearman"),
        "spearman_p": p_value("spearman"),
        "mass_on_pose_top3": None
        if observed["mass_on_pose_top"] is None
        else round(observed["mass_on_pose_top"], 4),
        "mass_null_median_max": null_summary("mass_on_pose_top"),
        "mass_p": p_value("mass_on_pose_top"),
        "mass_if_uniform": round(3 / (len(keys) - 1), 4),
        "n_perm": n_perm,
        "seconds": round(time.time() - t0, 1),
    }


def _fmt_ci(v, ci):
    return f"{v:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")


def markdown(rows) -> str:
    out = [
        "| arm | top-1 [95% CI] | no-signal | Spearman with pose (null median, max; p) | mass on pose top-3 (null median, max; p; uniform) |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        sn, mn = (
            r["spearman_null_median_max"] or ["—", "—"],
            r["mass_null_median_max"] or ["—", "—"],
        )
        out.append(
            f"| {r['arm']} | {_fmt_ci(r['top1'], r['top1_ci95'])} | {r['no_signal_level']:.3f} | "
            f"{r['spearman_with_pose']:.3f} ({sn[0]}, {sn[1]}; p={r['spearman_p']}) | "
            f"{r['mass_on_pose_top3']} ({mn[0]}, {mn[1]}; p={r['mass_p']}; {r['mass_if_uniform']}) |"
        )
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument(
        "--n-perm", type=int, default=19, help="label permutations (19: p floor 0.05)"
    )
    ap.add_argument(
        "--n-boot", type=int, default=1000, help="cluster-bootstrap resamples for top-1"
    )
    ap.add_argument("--k", type=int, default=3, help="neighbours for the kNN step")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--markdown", action="store_true", help="end with a markdown table on stderr"
    )
    args = ap.parse_args()

    catalog = build_catalog()
    d = catalog_descriptors(catalog)
    keep = held_out_learnable(d["y"], d["groups"])
    X, X_mirror, y, groups = (
        d["X"][keep],
        d["X_mirror"][keep],
        d["y"][keep],
        d["groups"][keep],
    )
    keys = sorted(set(y.tolist()))
    pose_sim = build_confusability({k: catalog[k] for k in keys})
    rows = []
    for name in args.arms:
        row = run_arm(
            name, X, X_mirror, y, groups, pose_sim, keys,
            n_perm=args.n_perm, n_boot=args.n_boot, seed=args.seed, k=args.k,
        )  # fmt: skip
        rows.append(row)
        print(json.dumps(row), flush=True)
    if args.markdown:
        print(markdown(rows), file=sys.stderr)


if __name__ == "__main__":
    main()
