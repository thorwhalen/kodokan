"""Learned-vs-DTW technique recognition experiments (data-appropriate, no GPU).

The feature bake-off showed DTW on hand-crafted angles can't tell techniques apart.
This module tests whether the bottleneck is the *classifier*, the *features*, or
tori/uke *role inconsistency*, with leave-one-out CV on the small dataset:

- feature modes: ``primary_angles`` (baseline), ``tori_angles`` (role-consistent —
  tori picked as the person left standing), ``tori_angles_pos``.
- methods: ``dtw_1nn`` (DTW nearest-neighbour), ``pool_centroid`` / ``pool_knn``
  (temporal-pyramid pooled descriptor + nearest-centroid / kNN), and ``pool_lda_knn``
  (LDA-reduced + kNN, if scikit-learn is available).

Everything is numpy (sklearn optional), appropriate for ~80 samples where deep nets
would overfit; the same harness scales to more techniques once more data is collected.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from kodokan.compare import _clean, compare, distance_matrix
from kodokan.descriptors import _angles, _norm_positions, _window
from kodokan.pose import PoseSequence


@dataclass
class ToriDecision:
    """Outcome of the tori/uke role heuristic, with a confidence margin.

    The "role-consistency is the dominant recognition lever" claim rests on this
    heuristic, so — per the adversarial review — every call is now instrumented.

    Attributes:
        index: Chosen tori slot (always a usable slot, even when abstaining).
        margin: Finish-frame hip-y separation between the two judoka in
            *torso-length* units (how much lower uke's hips sit than tori's).
            Larger = more confident; ``nan`` when the cue was unusable.
        fell_back: The hip-y cue was unusable, so the most-present slot was used.
        abstained: Low-confidence decision (``margin`` below the abstain
            threshold, or a fall-back) — the role label should not be trusted.
    """

    index: int
    margin: float
    fell_back: bool
    abstained: bool


def _window_torso_scale(kp: np.ndarray) -> float:
    """Robust body scale (median torso length) over a ``(F, P, 17, 3)`` window."""
    sho = (kp[:, :, 5, :2] + kp[:, :, 6, :2]) / 2
    hip = (kp[:, :, 11, :2] + kp[:, :, 12, :2]) / 2
    torso = np.linalg.norm(sho - hip, axis=-1)  # (F, P)
    scale = np.nanmedian(torso)
    return float(scale) if np.isfinite(scale) and scale > 1e-6 else 1.0


def tori_decision(
    pose_seq: PoseSequence,
    start_s: float,
    end_s: float,
    *,
    abstain_margin: float = 0.15,
) -> ToriDecision:
    """Tori (thrower) heuristic with a confidence margin and an abstain flag.

    Tori is the judoka whose hips stay highest (smallest image-y) over the last
    third of the demo — uke has been thrown to the ground. The margin is the two
    judoka's finish hip-y separation in torso-length units; below
    ``abstain_margin`` (or when the cue is unusable and we fall back to presence)
    the role assignment is unreliable and ``abstained`` is set. See
    :func:`tori_decision_stats` for aggregate fall-back/abstain rates.
    """
    kp = _window(pose_seq, start_s, end_s)  # (F, P, 17, 3)
    if len(kp) == 0:
        return ToriDecision(0, float("nan"), fell_back=True, abstained=True)
    last = kp[int(2 * len(kp) / 3) :]
    with warnings.catch_warnings():  # all-NaN slices are expected (handled below)
        warnings.simplefilter("ignore", RuntimeWarning)
        hip_y = np.nanmean(last[:, :, [11, 12], 1], axis=(0, 2))  # (P,)
    finite = np.isfinite(hip_y)
    if not finite.any():  # no finish-hip info at all -> presence fallback
        present = ~np.all(np.isnan(kp[..., 0]), axis=2)
        return ToriDecision(
            int(np.argmax(present.mean(0))),
            float("nan"),
            fell_back=True,
            abstained=True,
        )
    # lowest image-y = highest hips = tori. Slot choice matches the pre-instrumentation
    # tori_index exactly (nanargmin over available hips); only the margin is new.
    idx = int(np.nanargmin(hip_y))
    if finite.sum() < 2:  # only one judoka visible at finish -> margin unmeasurable
        return ToriDecision(idx, float("nan"), fell_back=False, abstained=True)
    margin = float((np.nanmax(hip_y) - np.nanmin(hip_y)) / _window_torso_scale(last))
    return ToriDecision(idx, margin, fell_back=False, abstained=margin < abstain_margin)


def tori_index(pose_seq: PoseSequence, start_s: float, end_s: float) -> int:
    """Heuristic tori slot (thin wrapper over :func:`tori_decision`).

    Backward-compatible: returns just the chosen slot. Use :func:`tori_decision`
    when you need the confidence margin / abstain flag.
    """
    return tori_decision(pose_seq, start_s, end_s).index


def tori_decision_stats(decisions: Iterable[ToriDecision]) -> dict:
    """Aggregate fall-back / abstain rates and median margin over decisions.

    The instrumentation the review asked for: run this over every demo's
    :func:`tori_decision` to see how often the "dominant lever" heuristic is
    actually confident vs. abstaining.
    """
    ds = list(decisions)
    n = len(ds)
    if n == 0:
        return {
            "n": 0,
            "fell_back_rate": 0.0,
            "abstain_rate": 0.0,
            "median_margin": float("nan"),
        }
    margins = [d.margin for d in ds if np.isfinite(d.margin)]
    return {
        "n": n,
        "fell_back_rate": round(sum(d.fell_back for d in ds) / n, 3),
        "abstain_rate": round(sum(d.abstained for d in ds) / n, 3),
        "median_margin": (
            round(float(np.median(margins)), 3) if margins else float("nan")
        ),
    }


def demo_feature(
    pose_seq: PoseSequence, start_s: float, end_s: float, *, mode: str
) -> np.ndarray:
    """Per-frame features for one demo under a role/feature mode."""
    kp = _window(pose_seq, start_s, end_s)
    F = len(kp)
    if F == 0:
        return np.empty((0, 1))
    if mode == "primary_angles":
        present = ~np.all(np.isnan(kp[..., 0]), axis=2)
        p = int(np.argmax(present.mean(0)))
    elif mode in ("tori_angles", "tori_angles_pos"):
        p = tori_index(pose_seq, start_s, end_s)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    if mode == "tori_angles_pos":
        feat = np.stack(
            [
                np.concatenate([_angles(kp[f, p]), _norm_positions(kp[f, p])])
                for f in range(F)
            ]
        )
    else:
        feat = np.stack([_angles(kp[f, p]) for f in range(F)])
    return _clean(feat)


def pooled_descriptor(feat: np.ndarray, *, levels=(1, 2, 4)) -> np.ndarray:
    """Temporal-pyramid pooled fixed-length descriptor (mean+std per segment)."""
    if len(feat) == 0:
        return np.zeros(1)
    parts = []
    for lv in levels:
        idx = np.linspace(0, len(feat), lv + 1).astype(int)
        for a, b in zip(idx[:-1], idx[1:]):
            seg = feat[a : max(b, a + 1)]
            parts.append(seg.mean(0))
            parts.append(seg.std(0))
    return np.concatenate(parts)


# ---- time-warp augmentation (#7, lever 4) ----
#
# The pooled descriptor is a temporal pyramid (mean+std over 1, 2 and 4 segments), so
# playing a demo uniformly faster or slower barely changes it. What does change it is
# where the action falls in the window: a demo's start and end are cut by hand and
# vary, and techniques differ in where their speed goes. A warp therefore trims a
# little of one end and bends time (``t -> t ** gamma``) before pooling.

#: The (gamma, trim at start, trim at end) of each time-warped copy.
TIME_WARPS = ((0.8, 0.05, 0.0), (1.25, 0.0, 0.05))


def time_warp_feature(
    feat: np.ndarray, *, gamma: float = 1.0, trim=(0.0, 0.0)
) -> np.ndarray:
    """``feat`` (frames x dims) with ``trim`` fractions cut from its ends and time bent by
    ``gamma`` (``> 1`` lingers on the start, ``< 1`` on the end), linearly interpolated,
    keeping the number of frames.

    >>> f = np.arange(10.0)[:, None]
    >>> bool(np.allclose(time_warp_feature(f), f))
    True
    >>> w = time_warp_feature(f, gamma=2.0).ravel()
    >>> bool(w[0] == 0 and w[-1] == 9 and w[5] < 5)
    True
    """
    n = len(feat)
    if n < 2:
        return feat.copy()
    lo, hi = trim[0] * (n - 1), (1 - trim[1]) * (n - 1)
    src = lo + (hi - lo) * np.linspace(0, 1, n) ** gamma
    a = np.floor(src).astype(int)
    b = np.minimum(a + 1, n - 1)
    w = (src - a)[:, None]
    return feat[a] * (1 - w) + feat[b] * w


# ---- horizontal-mirror augmentation (#7, lever 4) ----
#
# Mirroring a frame negates x and swaps every left/right keypoint label, so a
# left-handed demo becomes a right-handed one. Interior angles are reflection
# invariant, so a mirrored angle vector is the original with its l_/r_ entries swapped;
# hip-centered positions swap their L/R keypoints and negate x (the torso scale and the
# clip are reflection invariant). Exact at the feature level: no pose re-run needed.

# COCO-17: 0 nose, then (left, right) pairs 1/2 eyes ... 15/16 ankles
COCO_MIRROR = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15])


def _angle_mirror() -> np.ndarray:
    from kodokan.compare import ANGLE_NAMES

    swap = {"l_": "r_", "r_": "l_"}
    return np.array([ANGLE_NAMES.index(swap[n[:2]] + n[2:]) for n in ANGLE_NAMES])


def mirror_feature(feat: np.ndarray, *, mode: str) -> np.ndarray:
    """Per-frame features of the horizontally mirrored demo, from :func:`demo_feature`'s.

    ``mirror_feature(demo_feature(seq, ...), mode=m)`` equals ``demo_feature`` of the
    mirrored ``seq`` (tested), so mirrored training copies cost no pose estimation.
    """
    if len(feat) == 0:
        return feat
    perm = _angle_mirror()
    n_ang = len(perm)
    angles = feat[:, perm]
    if mode in ("primary_angles", "tori_angles"):
        return angles
    if mode != "tori_angles_pos":
        raise ValueError(f"unknown mode {mode!r}")
    pos = feat[:, n_ang:].reshape(len(feat), 17, 2)[:, COCO_MIRROR].copy()
    pos[..., 0] *= -1
    return np.concatenate([angles, pos.reshape(len(feat), -1)], axis=1)


# ---- two-person representations (#7, levers 2 and 6) ----


def person_feature(kp: np.ndarray, p: int) -> np.ndarray:
    """``tori_angles_pos`` per-frame features of person slot ``p`` of a ``(F, P, 17, 3)`` window."""
    if len(kp) == 0:
        return np.empty((0, 1))
    return _clean(
        np.stack([np.concatenate([_angles(f[p]), _norm_positions(f[p])]) for f in kp])
    )


#: How two people's *pooled* descriptors (tori's ``t``, uke's ``u``) become one:
#: ``tori`` and ``uke`` alone, ``ordered`` (both, tori first: uses the role), and
#: ``symmetric`` (mean and absolute difference: no role assignment can change it).
ROLE_ARMS = {
    "tori": lambda t, u: t,
    "uke": lambda t, u: u,
    "ordered": lambda t, u: np.concatenate([t, u]),
    "symmetric": lambda t, u: np.concatenate([(t + u) / 2, np.abs(t - u)]),
}


# ---- leave-one-out evaluation (LEAKAGE-FREE: all preprocessing fit on train fold) ----
#
# NOTE on a deeper confound: in the Kodokan dataset each technique class == one source
# video, so leave-one-DEMO-out trains and tests on reps from the SAME clip. The model
# can exploit clip-identity cues (people/gi/camera/background), so these numbers are an
# UPPER BOUND on true technique recognition. Honest validation needs >=2 independent
# source clips per technique and leave-one-CLIP-out (group CV by video_id). See
# misc/docs/adversarial-review.md.


def dtw_1nn_predict(feature_seqs: list[np.ndarray], labels) -> list:
    """Leave-one-out 1-NN by DTW distance; returns predicted label per item."""
    n = len(feature_seqs)
    d = distance_matrix(feature_seqs)  # symmetric: each pair aligned once
    d[~np.isfinite(d)] = np.inf
    np.fill_diagonal(d, np.inf)
    preds: list = [None] * n
    for i in range(n):
        best_j = int(np.argmin(d[i])) if n > 1 else -1
        preds[i] = labels[best_j] if best_j >= 0 and np.isfinite(d[i, best_j]) else None
    return preds


def _make_lda(shrinkage):
    """A fresh LDA, or ``None`` without scikit-learn (callers fall back to kNN).

    ``shrinkage=None`` is scikit-learn's default (SVD, unregularised); a float or
    ``"auto"`` (Ledoit-Wolf) uses the ``eigen`` solver, which shrinks the within-class
    covariance and still supports ``transform``. Shrinkage matters where features
    rival training rows (two-person descriptors: ~1200 features, ~1500 rows).
    """
    try:
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    except Exception:
        return None
    if shrinkage is None:
        return LinearDiscriminantAnalysis()
    return LinearDiscriminantAnalysis(solver="eigen", shrinkage=shrinkage)


def permute_clip_labels(y, groups, rng, *, strata=None) -> np.ndarray:
    """``y`` with whole clips' labels permuted, for a permutation null.

    Every sample of a group (clip) keeps one label, and the clips' labels are shuffled
    among the clips of the same stratum (e.g. the source), so each label keeps its
    number of clips per stratum. Assumes one label per group.

    >>> rng = np.random.default_rng(0)
    >>> y = np.array(["a", "a", "b", "c"]); g = np.array([0, 0, 1, 2])
    >>> out = permute_clip_labels(y, g, rng)
    >>> bool(out[0] == out[1]), sorted(set(out.tolist())) == ["a", "b", "c"]
    (True, True)
    """
    y, groups = np.asarray(y), np.asarray(groups)
    strata = np.zeros(len(y), dtype=int) if strata is None else np.asarray(strata)
    clips = list(dict.fromkeys(groups.tolist()))
    first = {g: int(np.flatnonzero(groups == g)[0]) for g in clips}
    for g in clips:
        in_clip = groups == g
        if len(set(y[in_clip].tolist())) > 1 or len(set(strata[in_clip].tolist())) > 1:
            raise ValueError(f"clip {g!r} has more than one label or stratum")
    new = {}
    for stratum in dict.fromkeys(strata[first[g]] for g in clips):
        members = [g for g in clips if strata[first[g]] == stratum]
        new.update(zip(members, rng.permutation([y[first[g]] for g in members])))
    return np.array([new[g] for g in groups.tolist()], dtype=y.dtype)


def knn_vote(distances, labels, *, k: int = 3, sources=None):
    """The label voted by the ``k`` nearest neighbours, one vote per source sample.

    ``sources[i]`` names the sample row ``i`` was made from (an augmented copy shares its
    original's): only each source's nearest row votes, so copies do not stack votes or
    shrink the effective ``k``. A tie goes to the tied label whose voter is nearest
    (not to the label that sorts first).

    >>> d, y = [0.1, 0.2, 0.3, 0.4], ["b", "a", "a", "b"]
    >>> knn_vote(d, y, k=2)  # one vote each: the nearest wins the tie
    'b'
    >>> knn_vote(d, y, k=3, sources=[0, 0, 1, 2])  # rows 0 and 1 are one source
    'b'
    """
    if k < 1:
        raise ValueError(f"k should be at least 1, got {k}")
    distances, labels = np.asarray(distances), np.asarray(labels).tolist()
    if not labels:
        raise ValueError("knn_vote needs at least one labelled neighbour")
    sources = np.arange(len(labels)) if sources is None else np.asarray(sources)
    votes: dict = {}  # label -> [count, rank of its nearest voter]
    seen: set = set()
    for rank, i in enumerate(np.argsort(distances, kind="stable")):
        if sources[i] in seen:
            continue
        seen.add(sources[i])
        count_rank = votes.setdefault(labels[i], [0, rank])
        count_rank[0] += 1
        if len(seen) == k:
            break
    label = min(votes, key=lambda lab: (-votes[lab][0], votes[lab][1]))
    return label


def loo_pooled_predict(
    X: np.ndarray,
    y: np.ndarray,
    *,
    method: str = "lda_knn",
    k: int = 3,
    groups=None,
    X_aug: np.ndarray | None = None,
    lda_shrinkage: float | str | None = None,
) -> np.ndarray:
    """Leave-one-out (or leave-one-GROUP-out) predictions; preprocessing fit on train only.

    If ``groups`` is given (e.g. source ``video_id`` per sample), each fold holds out ALL
    samples of one group — i.e. **leave-one-clip-out**, which removes within-clip
    leakage — and the fold's standardisation and model are fit once for the whole
    group. Otherwise it is plain leave-one-sample-out.

    ``X_aug`` (same shape as ``X``, row ``j`` an augmented copy of sample ``j``, e.g. the
    pooled :func:`mirror_feature`; or a stack of such copies, shape ``(k, n, d)``) adds the
    copies of the TRAIN-fold samples to each fold's training set; a held-out sample's own
    copies (and its group's) never train.

    ``lda_shrinkage`` (``lda_knn`` only): ``None`` for the unregularised LDA, or a
    float / ``"auto"`` for a shrinkage LDA (:func:`_make_lda`). A fold whose LDA fails
    (a singular fit) falls back to standardised kNN, and a warning counts such folds.

    The kNN step (:func:`knn_vote`) takes the ``k`` nearest *source* samples: an
    augmented copy and its original are one voter, so augmentation does not change the
    effective ``k``. A tied vote goes to the tied label with the nearest neighbour.
    """
    if method not in ("centroid", "knn", "lda_knn"):
        raise ValueError(f"unknown method {method!r}")
    n = len(X)
    aug = (
        None
        if X_aug is None
        else (X_aug[None] if np.ndim(X_aug) == 2 else np.asarray(X_aug))
    )
    if aug is not None and aug.shape[1:] != X.shape:
        raise ValueError(f"X_aug has shape {np.shape(X_aug)}; X has {X.shape}")
    folds = np.asarray(groups) if groups is not None else np.arange(n)
    preds = np.empty(n, dtype=y.dtype)
    fallbacks, n_folds = 0, 0
    for g in np.unique(folds):
        test = folds == g
        tr = ~test
        if not tr.any():
            raise ValueError(
                f"holding out group {g!r} leaves nothing to train on: give at least two groups"
            )
        n_folds += 1
        Xtr, ytr = X[tr], y[tr]
        src = np.flatnonzero(tr)  # the source sample of each training row
        if aug is not None:
            Xtr = np.vstack([Xtr, *aug[:, tr]])
            ytr = np.concatenate([ytr] * (1 + len(aug)))
            src = np.tile(src, 1 + len(aug))
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9  # fit on train fold only
        Xtr, Xte = (Xtr - mu) / sd, (X[test] - mu) / sd
        if method == "centroid":
            classes = np.unique(ytr)
            cents = np.stack([Xtr[ytr == c].mean(0) for c in classes])
            pred = [
                classes[int(np.argmin(np.linalg.norm(cents - xi, axis=1)))]
                for xi in Xte
            ]
        else:
            if method == "lda_knn":
                m = _make_lda(lda_shrinkage)
                try:
                    if m is None:
                        raise ImportError("scikit-learn is not installed")
                    Xtr, Xte = m.fit(Xtr, ytr).transform(Xtr), m.transform(Xte)
                except Exception:
                    fallbacks += 1  # singular fold: standardised kNN instead
            pred = [
                knn_vote(np.linalg.norm(Xtr - xi, axis=1), ytr, k=k, sources=src)
                for xi in Xte
            ]
        preds[test] = pred
    if fallbacks:
        warnings.warn(
            f"LDA failed on {fallbacks} of {n_folds} folds; they used standardised kNN",
            RuntimeWarning,
            stacklevel=2,
        )
    return preds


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


def _resample(n: int, rng, groups=None) -> np.ndarray:
    """One bootstrap draw of item indices (with repeats).

    Without ``groups`` the items are drawn independently. With ``groups`` whole
    groups are drawn (a **cluster bootstrap**) and every item of a drawn group comes
    with it: the right unit when items within a group are correlated, as demos cut
    from one clip are.
    """
    if groups is None:
        return rng.randint(0, n, n)
    groups = np.asarray(groups)
    _, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(inverse.max() + 1)]
    drawn = rng.randint(0, len(members), len(members))
    return np.concatenate([members[g] for g in drawn])


def _top1_balanced(
    yt: np.ndarray, yp: np.ndarray, classes, *, class_counts=None
) -> tuple[float, float]:
    """Top-1 and balanced accuracy (mean recall over the classes present in ``yt``).

    With ``class_counts`` (each class's number of items in the original sample) the
    recalls are weighted by how many times over each class was drawn
    (``count in yt / original count``): in a cluster bootstrap a class whose clips were
    drawn twice then counts twice, as it would in a sample of that size, instead of once,
    which made the balanced interval too narrow.
    """
    present = [c for c in classes if np.any(yt == c)]
    recs = np.array([(yp[yt == c] == c).mean() for c in present])
    if not len(recs):
        return float((yt == yp).mean()), np.nan
    if class_counts is None:
        return float((yt == yp).mean()), float(recs.mean())
    w = np.array([np.sum(yt == c) / class_counts[c] for c in present])
    return float((yt == yp).mean()), float(np.sum(w * recs) / np.sum(w))


def _class_counts(y: np.ndarray) -> dict:
    vals, cnts = np.unique(y, return_counts=True)
    return dict(zip(vals.tolist(), cnts.tolist()))


def _percentile_ci(v, alpha: float = 0.05) -> list[float]:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return [float("nan"), float("nan")]
    return [
        round(float(np.quantile(v, alpha / 2)), 3),
        round(float(np.quantile(v, 1 - alpha / 2)), 3),
    ]


def _bootstrap_ci(
    y_true, yp, classes, *, n_boot: int, seed: int, alpha: float = 0.05, groups=None
):
    """Percentile bootstrap CIs for (top-1, balanced) accuracy (cluster-wise with ``groups``)."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    counts = _class_counts(y_true) if groups is not None else None
    t1, bal = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        idx = _resample(n, rng, groups)
        t1[b], bal[b] = _top1_balanced(
            y_true[idx], yp[idx], classes, class_counts=counts
        )
    return _percentile_ci(t1, alpha), _percentile_ci(bal, alpha)


def classification_metrics(
    y_true, y_pred, *, n_boot: int = 0, seed: int = 0, groups=None
) -> dict:
    """Top-1, balanced (macro-recall), majority-class baseline, n_classes, n.

    Pass ``n_boot > 0`` to add 95% percentile-bootstrap confidence intervals
    (``top1_ci``/``balanced_ci``) — the rigor the review asked for, so small-n
    accuracy differences aren't over-read. Default ``n_boot=0`` is unchanged.

    Pass ``groups`` (the source clip of each item) to resample whole clips instead of
    single demos: demos cut from one clip are not independent, so the per-demo
    bootstrap is too narrow. In a resample a class drawn twice counts twice in the
    balanced mean (see :func:`_top1_balanced`). With ``groups`` the intervals hold the
    trained models fixed: they reflect which clips were scored, not training variability.
    """
    y_true = np.asarray(y_true)
    if len(y_true) == 0:  # empty dataset -> clean n=0 report (no crash / warnings)
        out = {
            "top1": float("nan"),
            "balanced": float("nan"),
            "majority_baseline": float("nan"),
            "n_classes": 0,
            "n": 0,
        }
        if n_boot > 0:
            out["top1_ci"] = out["balanced_ci"] = [float("nan"), float("nan")]
        return out
    yp = np.array([p if p is not None else -1 for p in y_pred])
    classes = np.unique(y_true)
    recalls = [float((yp[y_true == c] == c).mean()) for c in classes]
    _, cnts = np.unique(y_true, return_counts=True)
    out = {
        "top1": round(float((yp == y_true).mean()), 3),
        "balanced": round(float(np.mean(recalls)), 3),
        "majority_baseline": round(float(cnts.max() / len(y_true)), 3),
        "n_classes": int(len(classes)),
        "n": int(len(y_true)),
    }
    if n_boot > 0:
        out["top1_ci"], out["balanced_ci"] = _bootstrap_ci(
            y_true, yp, classes, n_boot=n_boot, seed=seed, groups=groups
        )
    return out


def per_class_metrics(y_true, y_pred) -> list[dict]:
    """One row per true class: ``n``, ``recall``, and ``precision`` (``None`` if never predicted).

    Sorted worst first (lowest recall, then most demos), so the classes a lever leaves
    behind are at the top. A ``None`` prediction counts as a miss.
    """
    y_true = np.asarray(y_true)
    yp = np.array([p if p is not None else -1 for p in y_pred])
    rows = []
    for c in np.unique(y_true):
        mask, predicted = y_true == c, yp == c
        rows.append(
            {
                "class": c.item() if hasattr(c, "item") else c,
                "n": int(mask.sum()),
                "recall": round(float((yp[mask] == c).mean()), 3),
                "precision": (
                    round(float((y_true[predicted] == c).mean()), 3)
                    if predicted.any()
                    else None
                ),
            }
        )
    return sorted(rows, key=lambda r: (r["recall"], -r["n"]))


def paired_difference(
    y_true, pred_a, pred_b, *, n_boot: int = 2000, seed: int = 0, groups=None
) -> dict:
    """Top-1 and balanced accuracy of A and B on the SAME items, and A − B with 95% CIs.

    Each bootstrap draw resamples the items (or, with ``groups``, whole clips) once and
    scores both arms on it, so the interval of the difference reflects the arms, not
    which demos were drawn. An interval that straddles 0 means "not distinguishable at
    this n". ``n_boot=0`` skips the intervals.
    """
    y_true = np.asarray(y_true)
    if not (len(y_true) == len(pred_a) == len(pred_b)):
        raise ValueError("paired predictions must cover the same items")
    pa = np.array([p if p is not None else -1 for p in pred_a])
    pb = np.array([p if p is not None else -1 for p in pred_b])
    classes = np.unique(y_true)
    a, b = _top1_balanced(y_true, pa, classes), _top1_balanced(y_true, pb, classes)
    out = {
        m: {
            "a": round(a[i], 3),
            "b": round(b[i], 3),
            "difference": round(a[i] - b[i], 3),
        }
        for i, m in enumerate(("top1", "balanced"))
    }
    if n_boot > 0:
        rng = np.random.RandomState(seed)
        counts = _class_counts(y_true) if groups is not None else None
        diffs = np.empty((n_boot, 2))
        for k in range(n_boot):
            idx = _resample(len(y_true), rng, groups)
            ra = _top1_balanced(y_true[idx], pa[idx], classes, class_counts=counts)
            rb = _top1_balanced(y_true[idx], pb[idx], classes, class_counts=counts)
            diffs[k] = (ra[0] - rb[0], ra[1] - rb[1])
        for i, m in enumerate(("top1", "balanced")):
            out[m]["ci95"] = _percentile_ci(diffs[:, i])
    return out


def _rankdata_avg(a: np.ndarray) -> np.ndarray:
    """Average ranks (tied values share their mean rank), numpy-only.

    Equivalent to ``scipy.stats.rankdata(a)`` (method ``"average"``); implemented
    here so :func:`roc_auc_distances` needs no scipy (keeping the metric usable in
    the numpy-only base install).
    """
    a = np.asarray(a, float)
    order = a.argsort(kind="mergesort")
    ranks = np.empty(len(a), float)
    ranks[order] = np.arange(1, len(a) + 1)
    sa = a[order]
    i, n = 0, len(a)
    while i < n:  # average the ranks within each run of equal values
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def roc_auc_distances(genuine, impostor) -> float:
    """Standard ROC-AUC for a *distance* score: ``P(impostor > genuine)`` (ties=0.5).

    Equals the Mann–Whitney U statistic divided by ``|genuine|·|impostor|`` — the
    "standard ROC-AUC" the review asked for (replacing the ad-hoc self-zero-dropping
    estimate). Larger = better separation (impostor demos sit farther than genuine
    ones). NaNs are dropped; returns ``nan`` if either side is empty.
    """
    g = np.asarray([v for v in genuine if np.isfinite(v)], float)
    im = np.asarray([v for v in impostor if np.isfinite(v)], float)
    if not len(g) or not len(im):
        return float("nan")
    r = _rankdata_avg(np.concatenate([g, im]))
    u_g = r[: len(g)].sum() - len(g) * (len(g) + 1) / 2  # #(genuine>impostor)+0.5·ties
    # AUC = P(impostor > genuine) + 0.5·P(tie) = 1 - U_g/(|g|·|im|)
    return float(1.0 - u_g / (len(g) * len(im)))


def _pairwise(feats: list, distance) -> np.ndarray:
    """Symmetric pairwise distance matrix over a list of feature sequences."""
    n = len(feats)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = distance(feats[i], feats[j])
    return D


def loo_medoid_separability(
    feats_by_tech: list, *, distance, per_demo: bool = False
) -> dict:
    """Leak-free (leave-one-demo-out medoid) technique-separability report.

    The earlier feature bake-off built each technique's medoid reference from
    *all* its demos, including the one being tested — so genuine distances were
    optimistically low and needed an ad-hoc self-zero filter. Here a held-out
    demo's GENUINE distance is measured to the medoid of its technique's *other*
    demos (true leave-one-out, no self-zero), and its IMPOSTOR distances to every
    other technique's medoid. Reports leave-one-out nearest-medoid accuracy and
    the standard ROC-AUC (:func:`roc_auc_distances`).

    Args:
        feats_by_tech: per technique, a list of per-demo feature arrays.
        distance: ``(feat_a, feat_b) -> float`` (e.g. normalized DTW).
        per_demo: also return ``per_demo`` — one ``{tech, genuine, impostor, correct}``
            per held-out demo, in input order — so callers can bootstrap without
            recomputing distances (see :func:`paired_bootstrap_separability`).
    """
    techs = [t for t in feats_by_tech if len(t) >= 2]
    n = len(techs)
    intra = [_pairwise(t, distance) for t in techs]
    full_medoid = [int(np.argmin(D.sum(1))) for D in intra]  # impostor reference
    genuine: list[float] = []
    impostor: list[float] = []
    correct = total = 0
    rows: list[dict] = []
    for i, t in enumerate(techs):
        for d in range(len(t)):
            others = [j for j in range(len(t)) if j != d]
            sub = intra[i][np.ix_(others, others)]
            loo_med = others[int(np.argmin(sub.sum(1)))]  # medoid of technique i \ {d}
            g = float(intra[i][d, loo_med])
            genuine.append(g)
            imp_here = [
                distance(t[d], techs[j][full_medoid[j]]) for j in range(n) if j != i
            ]
            impostor.extend(imp_here)
            if imp_here:
                total += 1
                correct += int(g < min(imp_here))
            rows.append(
                {
                    "tech": i,
                    "genuine": g,
                    "impostor": imp_here,
                    "correct": bool(imp_here) and g < min(imp_here),
                }
            )
    auc = roc_auc_distances(genuine, impostor)
    extra = {"per_demo": rows} if per_demo else {}
    return {
        "n_tech": n,
        "n_demos": len(genuine),
        # None (not nan) on degenerate input so the eval JSON stays valid.
        "accuracy": round(correct / total, 3) if total else None,
        "genuine_median": round(float(np.median(genuine)), 4) if genuine else None,
        "impostor_median": round(float(np.median(impostor)), 4) if impostor else None,
        "auc": round(auc, 3) if np.isfinite(auc) else None,
        **extra,
    }


def _rows_metrics(rows: list[dict]) -> tuple[float, float]:
    """(accuracy, ROC-AUC) of a list of ``per_demo`` rows."""
    acc = float(np.mean([r["correct"] for r in rows])) if rows else float("nan")
    gen = [r["genuine"] for r in rows]
    imp = [d for r in rows for d in r["impostor"]]
    return acc, roc_auc_distances(gen, imp)


def paired_bootstrap_separability(
    rows_a: list[dict], rows_b: list[dict], *, n_boot: int = 2000, seed: int = 0
) -> dict:
    """95% percentile-bootstrap CIs for A, B and the PAIRED difference A−B.

    ``rows_a``/``rows_b`` are ``per_demo`` outputs of :func:`loo_medoid_separability`
    over the SAME demos in the same order (e.g. two modalities on identical frames), so
    each resample draws the same demos for both — the difference CI then reflects only
    the modality, not which demos happened to be drawn. Distances are reused, not
    recomputed. A difference CI that straddles 0 means "not distinguishable at this n".
    """
    if len(rows_a) != len(rows_b):
        raise ValueError(
            f"paired rows differ in length: {len(rows_a)} vs {len(rows_b)}"
        )
    if any(a["tech"] != b["tech"] for a, b in zip(rows_a, rows_b)):
        raise ValueError("paired rows are not in the same technique order")
    rng = np.random.default_rng(seed)
    n = len(rows_a)
    stats = {
        k: [] for k in ("acc_a", "acc_b", "auc_a", "auc_b", "acc_diff", "auc_diff")
    }
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        acc_a, auc_a = _rows_metrics([rows_a[i] for i in idx])
        acc_b, auc_b = _rows_metrics([rows_b[i] for i in idx])
        for k, v in zip(
            stats, (acc_a, acc_b, auc_a, auc_b, acc_a - acc_b, auc_a - auc_b)
        ):
            stats[k].append(v)

    def ci(v):
        v = np.asarray(v, dtype=float)
        v = v[np.isfinite(v)]
        return [
            round(float(np.percentile(v, 2.5)), 3),
            round(float(np.percentile(v, 97.5)), 3),
        ]

    return {"n_demos": n, "n_boot": n_boot, **{k: ci(v) for k, v in stats.items()}}


def confusion_pairs(y_true, y_pred, *, top: int | None = None) -> list[dict]:
    """Most-frequent misclassifications as ``{true, pred, count}`` (off-diagonal).

    Per-class confusion that stays readable at many classes: instead of a dense
    N×N matrix it returns only the non-zero true→pred error cells, sorted by
    count. A ``pred`` of ``-1`` means an abstain/no-prediction.
    """
    y_true = np.asarray(y_true)
    yp = np.array([p if p is not None else -1 for p in y_pred])
    tally: dict[tuple, int] = {}
    for t, p in zip(y_true.tolist(), yp.tolist()):
        if t != p:
            tally[(t, p)] = tally.get((t, p), 0) + 1
    pairs = [
        {"true": t, "pred": p, "count": c}
        for (t, p), c in sorted(tally.items(), key=lambda kv: -kv[1])
    ]
    return pairs[:top] if top is not None else pairs


def held_out_learnable(y, groups) -> np.ndarray:
    """Boolean mask of the samples whose class is in at least two groups.

    Under leave-one-group-out, a class seen in one group only has no training sample
    when that group is held out, so its samples are always misclassified: their
    "confusions" are forced, not learned, and would read as similarity to whatever the
    model guessed. Keep only the samples a held-out fold can still get right.

    >>> held_out_learnable(["a", "a", "b", "b"], [0, 1, 2, 2]).tolist()
    [True, True, False, False]
    """
    y, groups = np.asarray(y), np.asarray(groups)
    seen: dict = {}
    for label, g in zip(y.tolist(), groups.tolist()):
        seen.setdefault(label, set()).add(g)
    return np.array([len(seen[label]) >= 2 for label in y.tolist()], dtype=bool)


def class_mean_similarity(X, y, *, decimals: int = 3) -> dict:
    """``target -> {other: weight}`` (0..1) from the distance between class-mean descriptors.

    Each class is the mean of its rows of ``X``; the means are z-scored per dimension and
    a pair's similarity is ``1 - distance / max distance``. The recognizer-free pose
    proxy (``flashcards.build_confusability`` is this over the catalog), as a pure
    function of ``(X, y)`` so a permutation null can rebuild it under shuffled labels.

    >>> X = [[0.0, 0.0], [0.0, 0.2], [1.0, 1.0], [5.0, 5.0]]
    >>> sim = class_mean_similarity(X, ["a", "a", "b", "c"])
    >>> sim["a"]["b"] > sim["a"]["c"], sim["a"]["c"]
    (True, 0.0)
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    keys = list(dict.fromkeys(y.tolist()))
    if len(keys) < 2:
        return {}
    M = np.stack([X[y == k].mean(axis=0) for k in keys])
    M = (M - M.mean(0)) / (M.std(0) + 1e-9)
    D = np.linalg.norm(M[:, None, :] - M[None, :, :], axis=-1)
    S = 1.0 - D / (D.max() + 1e-9)
    return {
        a: {b: float(round(S[i, j], decimals)) for j, b in enumerate(keys) if j != i}
        for i, a in enumerate(keys)
    }


def similarity_from_confusion(y_true, y_pred, *, symmetric: bool = True) -> dict:
    """``target -> {other: weight}`` (0..1) from a recognizer's confusions.

    ``weight`` is the share of ``target``'s samples predicted as ``other`` (off-diagonal
    only; abstains and self-predictions are ignored). With ``symmetric`` (default) the
    weight is the mean of both directions, so "a looks like b" implies "b looks like a",
    which suits distractor choice. Same shape as ``flashcards.build_confusability``, so it
    plugs into ``Quiz(similarity=...)``.
    """
    totals: dict = {}
    for t in np.asarray(y_true).tolist():
        totals[t] = totals.get(t, 0) + 1
    out: dict = {t: {} for t in totals}
    for row in confusion_pairs(y_true, y_pred):
        t, p, c = row["true"], row["pred"], row["count"]
        if p == -1 or p not in totals:
            continue
        out[t][p] = c / totals[t]
    if symmetric:
        sym: dict = {t: {} for t in out}
        for a, row in out.items():
            for b, w in row.items():
                sym[a][b] = sym[a].get(b, 0.0) + w / 2
                sym[b][a] = sym[b].get(a, 0.0) + w / 2
        out = sym
    return out


# Thin backward-compatible accuracy wrappers (top-1).
def dtw_1nn_accuracy(feature_seqs, labels) -> float:
    return classification_metrics(labels, dtw_1nn_predict(feature_seqs, labels))["top1"]


def pool_centroid_accuracy(X, y) -> float:
    return classification_metrics(y, loo_pooled_predict(X, y, method="centroid"))[
        "top1"
    ]


def pool_knn_accuracy(X, y, k: int = 3) -> float:
    return classification_metrics(y, loo_pooled_predict(X, y, method="knn", k=k))[
        "top1"
    ]


def pool_lda_knn_accuracy(X, y, k: int = 3) -> float | None:
    try:
        import sklearn.discriminant_analysis  # noqa: F401
    except Exception:
        return None
    return classification_metrics(y, loo_pooled_predict(X, y, method="lda_knn", k=k))[
        "top1"
    ]
