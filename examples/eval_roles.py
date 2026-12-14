"""Does knowing who is tori help recognition? A role ablation under leave-one-out (#7).

Four representations of each two-person demo, built from the same per-person features
(``tori_angles_pos``: joint angles and normalised positions) and the same heuristic
choice of tori (:func:`kodokan.recognize.tori_index`):

- ``tori``: the heuristic's tori only (what the app uses);
- ``uke``: the other judoka only (a control: if it does as well, the role adds little);
- ``ordered``: both, tori first (uses the role);
- ``symmetric``: both as (mean, absolute difference), which no role assignment can change.

Prints one JSON line per (representation, mirror), with accuracy and its *paired*
bootstrap difference from ``tori`` without mirroring, so that two arms are compared on
the same demos. Within-clip leave-one-out: upper bounds, as in ``eval_learned.py``.

The demos are those where *both* people have at least 4 usable frames (``eval_learned.py``
asks this of tori only), so ``n`` here can be smaller and the ``tori`` accuracy is not
directly comparable with its ``tori_angles_pos``; ``dropped`` counts the demos left out.

Read the two-person arms with ``lda_knn`` and mirroring with care: they have 1176
features against about 1500 training rows in 131 classes, where an unregularised LDA
does badly. Compare representations with ``--method centroid`` or ``--lda-shrinkage auto``
as well, and pass ``--cluster`` for intervals that resample whole clips.

Usage::

    PYTHONPATH=<repo> python examples/eval_roles.py
"""

import argparse
import json

import numpy as np

from kodokan import store
from kodokan.config import EVAL_MIN_TWO_PERSON_FRAC as MIN_2P
from kodokan.recognize import (
    ROLE_ARMS as ARMS,  # each arm combines the two people's *pooled* descriptors
    _window,
    loo_pooled_predict,
    mirror_feature,
    paired_difference,
    person_feature,
    pooled_descriptor,
    tori_index,
)

MODE = "tori_angles_pos"


def load_pairs():
    """``(tori_features, uke_features)`` per demo, the technique label of each, and how many
    demos were dropped because one person had too few usable frames."""
    ps, ss = store.pose_store(), store.segments_store()
    pairs, labels, n_classes, dropped = [], [], 0, 0
    for vid in sorted(ps):
        seq = ps[vid]
        rec = ss[vid] if vid in ss else {}
        found = []
        for d in rec.get("demos", []):
            if d.get("two_person_frac", 0) < MIN_2P:
                continue
            kp = _window(seq, d["start_s"], d["end_s"])
            if len(kp) == 0:
                continue
            tori = tori_index(seq, d["start_s"], d["end_s"])
            # uke is "the other" slot only when there are two (pose and track can keep more)
            assert kp.shape[1] == 2, f"expected two person slots, got {kp.shape[1]}"
            pair = (person_feature(kp, tori), person_feature(kp, 1 - tori))
            if min(map(len, pair)) >= 4:
                found.append(pair)
            else:
                dropped += 1
        if len(found) >= 3:
            pairs.extend(found)
            labels.extend([n_classes] * len(found))
            n_classes += 1
    return pairs, np.array(labels), dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--method", default="lda_knn", choices=["centroid", "knn", "lda_knn"]
    )
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument(
        "--lda-shrinkage",
        default=None,
        help='LDA shrinkage for lda_knn: a float or "auto" (default: none)',
    )
    ap.add_argument(
        "--cluster",
        action="store_true",
        help="bootstrap whole clips, not single demos (demos of one clip are correlated)",
    )
    args = ap.parse_args()
    shrinkage = args.lda_shrinkage
    if shrinkage not in (None, "auto"):
        shrinkage = float(shrinkage)

    pairs, y, dropped = load_pairs()
    described = {
        False: [tuple(pooled_descriptor(f) for f in pair) for pair in pairs],
        True: [
            tuple(pooled_descriptor(mirror_feature(f, mode=MODE)) for f in pair)
            for pair in pairs
        ],
    }
    baseline = None
    groups = y if args.cluster else None  # one clip per technique: the label is the clip
    for mirror in (False, True):
        for arm, combine in ARMS.items():
            X = np.stack([combine(t, u) for t, u in described[False]])
            X_aug = (
                np.stack([combine(t, u) for t, u in described[True]])
                if mirror
                else None
            )
            pred = loo_pooled_predict(
                X, y, method=args.method, X_aug=X_aug, lda_shrinkage=shrinkage
            )
            baseline = pred if baseline is None else baseline
            print(
                json.dumps(
                    {
                        "arm": arm,
                        "mirror": mirror,
                        "method": args.method,
                        "n": len(y),
                        "dropped": dropped,
                        "n_classes": int(y.max()) + 1,
                        "accuracy": round(float((pred == y).mean()), 3),
                        "vs_tori": paired_difference(
                            y, pred, baseline, n_boot=args.n_boot, groups=groups
                        )["top1"],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
