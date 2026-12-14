"""Re-measure the recognition levers on one harness, both protocols, paired (#7).

Every arm is scored on the SAME demos, under two protocols:

- ``within``: leave-one-demo-out over the clips with at least 3 usable demos, label =
  the clip (one clip per technique). Clip identity leaks into it, so it is an upper
  bound: the number the earlier comments on #7 reported.
- ``cross``: leave-one-CLIP-out over the techniques present in at least two independent
  sources (Kodokan-IJF, Efficient Judo), label = the technique. The honest protocol.

Each arm reports top-1 and balanced accuracy with 95% intervals from a **cluster
bootstrap over clips** (demos of one clip are not independent, so a per-demo bootstrap
is too narrow), and its **paired** difference from the baseline arm on the same
resamples. The arms are the levers already measured on #7 (mirror augmentation, the
role-free two-person descriptor) plus the shrinkage LDA the role ablation suggested.

Usage::

    PYTHONPATH=<repo> python examples/eval_levers.py --n-boot 1000 --markdown
    PYTHONPATH=<repo> python examples/eval_levers.py --protocols cross --arms base mirror

Data already on disk only (``KODOKAN_DATA_DIR`` or ``~/kodokan_data``); nothing is
downloaded or written.
"""

import argparse
import json
import sys
import time
import warnings
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from kodokan import store
from kodokan.acquire import SOURCES, canonical_technique_key, source_clips_dir
from kodokan.config import EVAL_MIN_TWO_PERSON_FRAC as MIN_2P
from kodokan.recognize import (
    ROLE_ARMS,
    _window,
    classification_metrics,
    loo_pooled_predict,
    mirror_feature,
    time_warp_feature,
    TIME_WARPS,
    paired_difference,
    person_feature,
    pooled_descriptor,
    tori_index,
)

MODE = "tori_angles_pos"
MIN_FRAMES = 4  # usable frames per person, as in eval_roles.py
MIN_DEMOS_WITHIN = 3  # demos per clip for the within-clip protocol, as in eval_learned.py


@dataclass(frozen=True)
class Arm:
    """One lever setting: a two-person representation, a classifier, and augmentation."""

    representation: str  # a key of ROLE_ARMS
    method: str = "lda_knn"  # centroid | knn | lda_knn
    shrinkage: float | str | None = None  # LDA shrinkage (lda_knn only)
    mirror: bool = False
    warp: bool = False  # time-warped copies (TIME_WARPS), lever 4


#: The baseline is what the app uses: tori's features, unregularised LDA + kNN.
ARMS = {
    "base": Arm("tori"),
    "mirror": Arm("tori", mirror=True),
    "shrink": Arm("tori", shrinkage="auto"),
    "shrink_mirror": Arm("tori", shrinkage="auto", mirror=True),
    "sym": Arm("symmetric"),
    "sym_mirror": Arm("symmetric", mirror=True),
    "sym_shrink": Arm("symmetric", shrinkage="auto"),
    "sym_shrink_mirror": Arm("symmetric", shrinkage="auto", mirror=True),
    "sym_centroid": Arm("symmetric", method="centroid"),
    "warp": Arm("tori", warp=True),
    "sym_shrink_warp": Arm("symmetric", shrinkage="auto", warp=True),
}


@dataclass(frozen=True)
class Demo:
    vid: str
    technique: str
    source: str
    pooled: tuple  # (tori, uke) pooled descriptors
    pooled_mirror: tuple  # the same, horizontally mirrored
    pooled_warps: tuple = ()  # one (tori, uke) pair per TIME_WARPS entry


def _source_of(vid: str, rec: dict) -> str:
    if rec.get("source"):
        return rec["source"]
    for src in SOURCES:
        if any(source_clips_dir(src).glob(f"*({vid}).mp4")):
            return src
    return "unknown"


def load_demos() -> tuple[list[Demo], int]:
    """Every two-person demo whose two people both have enough usable frames, and
    how many were dropped for lack of frames."""
    ps, ss = store.pose_store(), store.segments_store()
    demos, dropped = [], 0
    for vid in sorted(ps):
        try:  # robust to a clip being written by a concurrent batch run
            seq = ps[vid]
            rec = ss[vid] if vid in ss else {}
        except Exception:
            continue
        key = rec.get("technique_key") or canonical_technique_key(
            rec.get("technique", vid)
        )
        source = None
        for d in rec.get("demos", []):
            if d.get("two_person_frac", 0) < MIN_2P:
                continue
            kp = _window(seq, d["start_s"], d["end_s"])
            if len(kp) == 0:
                continue
            if kp.shape[1] != 2:
                raise ValueError(f"{vid}: expected two person slots, got {kp.shape[1]}")
            tori = tori_index(seq, d["start_s"], d["end_s"])
            pair = (person_feature(kp, tori), person_feature(kp, 1 - tori))
            if min(map(len, pair)) < MIN_FRAMES:
                dropped += 1
                continue
            source = source or _source_of(vid, rec)
            demos.append(
                Demo(
                    vid,
                    key,
                    source,
                    tuple(pooled_descriptor(f) for f in pair),
                    tuple(pooled_descriptor(mirror_feature(f, mode=MODE)) for f in pair),
                    tuple(
                        tuple(pooled_descriptor(time_warp_feature(f, gamma=g, trim=(a, b))) for f in pair)
                        for g, a, b in TIME_WARPS
                    ),
                )
            )
    return demos, dropped


def protocol_sets(demos: list[Demo], protocols) -> Iterator[tuple[str, list[Demo], np.ndarray, bool]]:
    """``(name, demos, labels, hold_out_clips)`` for each protocol asked for."""
    if "within" in protocols:
        counts: dict[str, int] = {}
        for d in demos:
            counts[d.vid] = counts.get(d.vid, 0) + 1
        kept = [d for d in demos if counts[d.vid] >= MIN_DEMOS_WITHIN]
        yield "within", kept, np.array([d.vid for d in kept]), False
    if "cross" in protocols:
        sources: dict[str, set] = {}
        for d in demos:
            sources.setdefault(d.technique, set()).add(d.source)
        kept = [d for d in demos if len(sources[d.technique]) >= 2]
        yield "cross", kept, np.array([d.technique for d in kept]), True


def predict(arm: Arm, demos: list[Demo], y: np.ndarray, groups, hold_out_clips: bool, *, k: int = 3):
    combine = ROLE_ARMS[arm.representation]
    X = np.stack([combine(*d.pooled) for d in demos])
    copies = []
    if arm.mirror:
        copies.append(np.stack([combine(*d.pooled_mirror) for d in demos]))
    if arm.warp:
        copies += [np.stack([combine(*d.pooled_warps[i]) for d in demos]) for i in range(len(TIME_WARPS))]
    X_aug = np.stack(copies) if copies else None
    return loo_pooled_predict(
        X,
        y,
        method=arm.method,
        groups=groups if hold_out_clips else None,
        X_aug=X_aug,
        lda_shrinkage=arm.shrinkage,
        k=k,
    )


def no_signal_level(y: np.ndarray, groups=None) -> float:
    """Expected top-1 of a guesser that ignores the features and draws a label with the
    training fold's class frequencies, under the same hold-out as the evaluation.

    Holding out a clip removes that clip's demos, leaving its technique one training clip
    against two for the others, so across sources this sits below ``1 / n_classes``: it,
    not the uniform guess, is the chance level.

    >>> round(float(no_signal_level(np.array([0, 0, 1, 1]), np.array([0, 1, 2, 3]))), 3)
    0.333
    """
    folds = np.arange(len(y)) if groups is None else np.asarray(groups)
    hits = 0.0
    for g in np.unique(folds):
        test = folds == g
        ytr = y[~test]
        hits += sum(np.mean(ytr == t) for t in y[test])
    return float(hits / len(y))


def _fmt(m: dict, key: str) -> str:
    ci = m.get(f"{key}_ci95")
    return f"{m[key]:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")


def markdown(rows: list[dict]) -> str:
    out = [
        "| protocol | arm | top-1 [95% CI] | balanced [95% CI] | top-1 vs base [95% CI] |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        d = r["vs_base"]["top1"]
        ci = d.get("ci95")
        diff = f"{d['difference']:+.3f}" + (f" [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "")
        out.append(
            f"| {r['protocol']} | {r['arm']} | {_fmt(r, 'top1')} | {_fmt(r, 'balanced')} | "
            f"{'—' if r['arm'] == 'base' else diff} |"
        )
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--protocols", nargs="+", default=["within", "cross"], choices=["within", "cross"])
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--n-boot", type=int, default=1000, help="cluster-bootstrap resamples (0 skips)")
    ap.add_argument("--k", type=int, default=3, help="neighbours for the kNN arms")
    ap.add_argument("--markdown", action="store_true", help="end with a markdown table")
    args = ap.parse_args()

    demos, dropped = load_demos()
    arms = ["base"] + [a for a in args.arms if a != "base"]
    rows = []
    for name, kept, y, hold_out in protocol_sets(demos, args.protocols):
        groups = np.array([d.vid for d in kept])
        base_pred = None
        for arm_name in arms:
            arm = ARMS[arm_name]
            t0 = time.time()
            with warnings.catch_warnings(record=True) as caught:
                # counted into the row, not printed per fold: a collinear (degenerate)
                # LDA fit shows up there instead of being silenced
                warnings.simplefilter("always")
                pred = predict(arm, kept, y, groups, hold_out, k=args.k)
            warned = {}
            for w in caught:
                key = str(w.message).split(".")[0][:60]
                warned[key] = warned.get(key, 0) + 1
            base_pred = pred if base_pred is None else base_pred
            m = classification_metrics(y, pred, n_boot=args.n_boot, groups=groups)
            row = {
                "protocol": name,
                "arm": arm_name,
                **{k: v for k, v in vars(arm).items()},
                "n_demos": m["n"],
                "n_classes": m["n_classes"],
                "n_clips": int(len(set(groups))),
                "k": args.k,
                "warnings": warned,
                "dropped_for_frames": dropped,
                "top1": m["top1"],
                "top1_ci95": m.get("top1_ci"),
                "balanced": m["balanced"],
                "balanced_ci95": m.get("balanced_ci"),
                "majority_baseline": m["majority_baseline"],
                "uniform_guess": round(1.0 / m["n_classes"], 4),
                "no_signal_level": round(no_signal_level(y, groups if hold_out else None), 4),
                "vs_base": paired_difference(
                    y, pred, base_pred, n_boot=args.n_boot, groups=groups
                ),
                "seconds": round(time.time() - t0, 1),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    if args.markdown:
        print(markdown(rows), file=sys.stderr)


if __name__ == "__main__":
    main()
