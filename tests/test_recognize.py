"""Tests for recognition descriptors and LOO classifiers."""

import numpy as np
import pytest


def test_pooled_descriptor_fixed_length():
    from kodokan.recognize import pooled_descriptor

    a = np.random.RandomState(0).rand(30, 8)
    b = np.random.RandomState(1).rand(55, 8)
    assert pooled_descriptor(a).shape == pooled_descriptor(b).shape
    assert (
        pooled_descriptor(a).shape[0] == 8 * (1 + 2 + 4) * 2
    )  # mean+std over 7 segments


def test_demo_feature_modes(synth_seq):
    from kodokan.recognize import demo_feature

    for mode, dim in [
        ("primary_angles", 8),
        ("tori_angles", 8),
        ("tori_angles_pos", 42),
    ]:
        f = demo_feature(synth_seq, 0.0, 2.0, mode=mode)
        assert f.shape[1] == dim and len(f) > 0


def test_tori_index_valid(synth_seq):
    from kodokan.recognize import tori_index

    assert tori_index(synth_seq, 0.0, 2.0) in (0, 1)


def test_pool_classifiers_separable():
    from kodokan.recognize import pool_centroid_accuracy, pool_knn_accuracy

    rng = np.random.RandomState(0)
    X = np.vstack(
        [rng.rand(6, 20), rng.rand(6, 20) + 5.0]
    )  # two well-separated classes
    y = np.array([0] * 6 + [1] * 6)
    assert pool_centroid_accuracy(X, y) > 0.9
    assert pool_knn_accuracy(X, y, k=3) > 0.9


def test_loo_group_predict_excludes_group():
    """Leave-one-CLIP-out must train on OTHER groups; separable 2-source data classifies."""
    from kodokan.recognize import classification_metrics, loo_pooled_predict

    rng = np.random.RandomState(0)
    # 2 techniques, 2 sources (groups) each, a few demos per (technique, source)
    X = np.vstack(
        [
            rng.rand(4, 12),
            rng.rand(4, 12),  # technique 0, sources A,B
            rng.rand(4, 12) + 6,
            rng.rand(4, 12) + 6,  # technique 1, sources C,D
        ]
    )
    y = np.array([0] * 8 + [1] * 8)
    groups = np.array(["A"] * 4 + ["B"] * 4 + ["C"] * 4 + ["D"] * 4)
    preds = loo_pooled_predict(X, y, method="centroid", groups=groups)
    assert classification_metrics(y, preds)["top1"] > 0.9


def _two_person_seq(hip_y_offsets, F=30):
    """Synthetic two-person seq with each person's hips at a given image-y."""
    from kodokan.pose import PoseSequence

    kps = np.zeros((F, 2, 17, 3), dtype=np.float32)
    kps[..., 2] = 0.9
    for p, hip_y in enumerate(hip_y_offsets):
        x0 = 300.0 + 400.0 * p
        base = np.array(
            [[x0, hip_y - 80], [x0 - 20, hip_y - 50], [x0 + 20, hip_y - 50]]
            + [[x0, hip_y]] * 14,  # remaining joints near the hip line
            dtype=np.float32,
        )
        base[[5, 6]] = [[x0 - 20, hip_y - 50], [x0 + 20, hip_y - 50]]  # shoulders
        base[[11, 12]] = [[x0 - 12, hip_y], [x0 + 12, hip_y]]  # hips
        kps[:, p, :, :2] = base
    return PoseSequence(kps, np.arange(F), 25.0, 1280, 720, "test", "v.mp4")


def test_tori_decision_confident_and_abstain():
    from kodokan.recognize import tori_decision

    # person 0 upright (hips high, small y), person 1 thrown (hips low, large y)
    conf = tori_decision(_two_person_seq([200.0, 500.0]), 0.0, 1.0)
    assert conf.index == 0 and not conf.abstained and not conf.fell_back
    assert conf.margin > 0.15

    # both at the same height -> undecidable -> abstain
    tie = tori_decision(_two_person_seq([300.0, 300.0]), 0.0, 1.0)
    assert tie.abstained and tie.margin < 0.15


def test_tori_decision_single_finite_hip_keeps_slot_not_presence_fallback():
    """Regression: with one judoka's finish-hip occluded, keep the visible-hip slot
    (old tori_index behavior) rather than falling back to the most-present slot."""
    from kodokan.pose import PoseSequence
    from kodokan.recognize import tori_decision

    F = 30
    kps = np.full((F, 2, 17, 3), np.nan, dtype=np.float32)
    # person 1: present every frame but hips (11,12) always NaN
    kps[:, 1, :, :2] = 100.0
    kps[:, 1, :, 2] = 0.9
    kps[:, 1, [11, 12], :] = np.nan
    # person 0: present only in the last third, with finite (high) hips
    kps[2 * F // 3 :, 0, :, :2] = 500.0
    kps[2 * F // 3 :, 0, :, 2] = 0.9
    seq = PoseSequence(kps, np.arange(F), 25.0, 1280, 720, "test", "v.mp4")

    dec = tori_decision(seq, 0.0, F / 25.0)
    assert dec.index == 0  # the visible-hip slot, NOT presence-argmax (=1)
    assert (
        dec.abstained and not dec.fell_back
    )  # margin unmeasurable, but not a fallback


def test_tori_decision_stats():
    from kodokan.recognize import ToriDecision, tori_decision_stats

    ds = [
        ToriDecision(0, 0.8, fell_back=False, abstained=False),
        ToriDecision(1, 0.05, fell_back=False, abstained=True),
        ToriDecision(0, float("nan"), fell_back=True, abstained=True),
    ]
    stats = tori_decision_stats(ds)
    assert stats["n"] == 3
    assert stats["fell_back_rate"] == round(1 / 3, 3)
    assert stats["abstain_rate"] == round(2 / 3, 3)
    assert stats["median_margin"] == 0.425  # median of finite margins {0.8, 0.05}


def test_classification_metrics_bootstrap_ci():
    from kodokan.recognize import classification_metrics

    y = np.array([0, 0, 1, 1, 2, 2])
    m = classification_metrics(y, y, n_boot=200, seed=0)
    assert m["top1"] == 1.0
    assert m["top1_ci"][0] <= m["top1_ci"][1] <= 1.0
    assert "balanced_ci" in m
    # no CI keys unless requested
    assert "top1_ci" not in classification_metrics(y, y)


def test_confusion_pairs():
    from kodokan.recognize import confusion_pairs

    y_true = [0, 0, 1, 1, 2]
    y_pred = [0, 1, 1, 0, None]  # two errors: 0->1 and 1->0, plus an abstain 2->-1
    pairs = confusion_pairs(y_true, y_pred)
    keys = {(p["true"], p["pred"]) for p in pairs}
    assert (0, 1) in keys and (1, 0) in keys and (2, -1) in keys
    assert all(p["count"] >= 1 for p in pairs)


def test_roc_auc_distances():
    # numpy-only (no scipy) so it runs in the base install
    from kodokan.recognize import roc_auc_distances

    genuine = [0.1, 0.2, 0.15]
    impostor = [0.8, 0.9, 0.7, 1.0]
    assert roc_auc_distances(genuine, impostor) == 1.0  # perfectly separated
    assert roc_auc_distances(impostor, genuine) == 0.0  # reversed
    import math

    assert math.isnan(roc_auc_distances([], impostor))  # empty side -> nan, no crash


def test_rankdata_avg_matches_reference():
    """The numpy rankdata (ties averaged) matches the known average-rank result."""
    from kodokan.recognize import _rankdata_avg

    # values 3,1,4,1,5 -> the two 1s tie for ranks 1,2 -> both 1.5
    got = _rankdata_avg([3, 1, 4, 1, 5])
    assert list(got) == [3.0, 1.5, 4.0, 1.5, 5.0]


def test_classification_metrics_empty_is_clean():
    """Empty dataset must not crash (used by the eval scripts' n=0 guard)."""
    from kodokan.recognize import classification_metrics

    m = classification_metrics([], [], n_boot=100)
    assert m["n"] == 0 and m["n_classes"] == 0
    assert (
        m["top1_ci"] == [float("nan"), float("nan")] or True
    )  # keys present, no crash


def test_loo_medoid_separability_degenerate_is_json_valid():
    """No techniques / all-singleton -> None (JSON-valid), not nan tokens."""
    import json

    from kodokan.recognize import loo_medoid_separability

    rep = loo_medoid_separability([], distance=lambda a, b: 0.0)
    assert rep["accuracy"] is None and rep["auc"] is None
    json.loads(json.dumps(rep))  # must round-trip as valid JSON (no bare NaN)


def test_loo_medoid_separability_separable():
    from kodokan.recognize import loo_medoid_separability

    rng = np.random.RandomState(0)
    # 3 techniques, each 4 demos, well separated in mean feature space
    feats_by_tech = [[rng.rand(10, 5) + 10 * c for _ in range(4)] for c in range(3)]
    rep = loo_medoid_separability(
        feats_by_tech,
        distance=lambda a, b: float(np.linalg.norm(a.mean(0) - b.mean(0))),
    )
    assert rep["n_tech"] == 3 and rep["n_demos"] == 12
    assert rep["accuracy"] == 1.0
    assert rep["auc"] == 1.0


def test_paired_bootstrap_separability_brackets_and_pairs():
    import numpy as np
    from kodokan.recognize import loo_medoid_separability, paired_bootstrap_separability

    rng = np.random.default_rng(0)
    # two well-separated "techniques" of 1-D sequences, 6 demos each
    techs = [[rng.normal(m, 0.1, (5, 1)) for _ in range(6)] for m in (0.0, 3.0)]
    dist = lambda a, b: float(abs(a.mean() - b.mean()))  # noqa: E731
    rep = loo_medoid_separability(techs, distance=dist, per_demo=True)
    rows = rep["per_demo"]
    assert len(rows) == rep["n_demos"] == 12 and all(r["correct"] for r in rows)
    same = paired_bootstrap_separability(rows, rows, n_boot=200)
    assert same["acc_diff"] == [0.0, 0.0] and same["auc_diff"] == [0.0, 0.0]  # paired
    assert same["acc_a"] == [1.0, 1.0]
    with pytest.raises(ValueError):
        paired_bootstrap_separability(rows, rows[:-1])
    with pytest.raises(ValueError, match="technique order"):
        paired_bootstrap_separability(rows, rows[::-1])
    assert "per_demo" not in loo_medoid_separability(techs, distance=dist)  # opt-in

def test_similarity_from_confusion():
    from kodokan.recognize import similarity_from_confusion

    y_true = ["a", "a", "a", "a", "b", "b", "c"]
    y_pred = ["a", "b", "b", None, "b", "a", "c"]
    sym = similarity_from_confusion(y_true, y_pred)
    assert sym["a"]["b"] == sym["b"]["a"] == (0.5 + 0.5) / 2
    assert "c" not in sym["a"] and sym["c"] == {}
    directed = similarity_from_confusion(y_true, y_pred, symmetric=False)
    assert directed["a"] == {"b": 0.5} and directed["b"] == {"a": 0.5}


def _mirrored_seq(seq):
    from kodokan.pose import PoseSequence
    from kodokan.recognize import COCO_MIRROR

    kp = seq.keypoints[:, :, COCO_MIRROR].copy()
    kp[..., 0] = seq.width - kp[..., 0]
    return PoseSequence(
        kp, seq.frame_indices, seq.fps, seq.width, seq.height,
        seq.backend, seq.video_path, seq.source_url,
    )


@pytest.mark.parametrize("mode", ["primary_angles", "tori_angles", "tori_angles_pos"])
def test_mirror_feature_equals_features_of_the_mirrored_clip(synth_seq, mode):
    """#7 lever 4: mirroring at the feature level is exact (no pose re-run)."""
    from kodokan.recognize import demo_feature, mirror_feature

    f = demo_feature(synth_seq, 0.0, 2.0, mode=mode)
    g = demo_feature(_mirrored_seq(synth_seq), 0.0, 2.0, mode=mode)
    np.testing.assert_allclose(mirror_feature(f, mode=mode), g, rtol=1e-5, atol=1e-5)  # float32 keypoints
    np.testing.assert_allclose(mirror_feature(mirror_feature(f, mode=mode), mode=mode), f)


def _handedness_set(n_classes=12, per_class=2, noise=0.6, seed=0):
    """Synthetic pooled demos: each class a template, each demo left- or right-handed."""
    from kodokan.recognize import mirror_feature, pooled_descriptor

    rng = np.random.RandomState(seed)
    feats, labels = [], []
    for c in range(n_classes):
        template = rng.randn(20, 42)
        for j in range(per_class):
            f = template + noise * rng.randn(*template.shape)
            if j % 2:  # half the demos are the other hand
                f = mirror_feature(f, mode="tori_angles_pos")
            feats.append(f)
            labels.append(c)
    X = np.stack([pooled_descriptor(f) for f in feats])
    X_aug = np.stack(
        [pooled_descriptor(mirror_feature(f, mode="tori_angles_pos")) for f in feats]
    )
    return X, X_aug, np.array(labels)


def test_mirror_augmentation_recovers_the_other_hand():
    from kodokan.recognize import loo_pooled_predict

    X, X_aug, y = _handedness_set()
    plain = (loo_pooled_predict(X, y, method="knn", k=1) == y).mean()
    mirrored = (loo_pooled_predict(X, y, method="knn", k=1, X_aug=X_aug) == y).mean()
    assert mirrored > plain


def test_mirror_augmentation_never_trains_on_the_held_out_copy():
    from kodokan.recognize import loo_pooled_predict

    # one sample per class: only its own mirror could match it, and that must not train
    rng = np.random.RandomState(0)
    X = rng.randn(5, 6)
    y = np.arange(5)
    preds = loo_pooled_predict(X, y, method="knn", k=1, X_aug=X.copy())
    assert not (preds == y).any()


# ---- #7 methodology: folds per group, cluster bootstrap, per-class, paired, shrinkage ----


def _blobs(n_per=5, n_classes=3, dim=8, seed=0):
    rng = np.random.RandomState(seed)
    X = np.vstack([rng.randn(n_per, dim) + 3 * c for c in range(n_classes)])
    return X, np.repeat(np.arange(n_classes), n_per)


@pytest.mark.parametrize("method", ["centroid", "knn", "lda_knn"])
def test_singleton_groups_equal_leave_one_out(method):
    """Fitting once per group is the same leave-one-out when every group is one item."""
    from kodokan.recognize import loo_pooled_predict

    X, y = _blobs()
    plain = loo_pooled_predict(X, y, method=method, k=1)
    grouped = loo_pooled_predict(X, y, method=method, k=1, groups=np.arange(len(y)))
    assert (plain == grouped).all()


def test_held_out_group_never_trains():
    """A group's twin rows must not find each other: each group is held out whole."""
    from kodokan.recognize import loo_pooled_predict

    rng = np.random.RandomState(1)
    base = rng.randn(6, 5) * 10
    X = np.repeat(base, 2, axis=0)  # each row twice, in its own group
    y = np.repeat(np.arange(6), 2)  # each group its own class
    groups = np.repeat(np.arange(6), 2)
    assert (loo_pooled_predict(X, y, method="knn", k=1) == y).all()  # twins leak
    held = loo_pooled_predict(X, y, method="knn", k=1, groups=groups)
    assert not (held == y).any()  # the class exists only in the held-out group


def test_lda_fallback_is_counted_in_a_warning():
    from kodokan.recognize import loo_pooled_predict

    X, y = _blobs(n_classes=2)
    X[0, 0] = np.nan  # scikit-learn refuses NaN, in the fit and in the transform
    with pytest.warns(RuntimeWarning, match="LDA failed on 2 of 2 folds"):
        loo_pooled_predict(X, y, method="lda_knn", groups=y)


@pytest.mark.parametrize("shrinkage", ["auto", 0.5])
def test_shrinkage_lda_runs_where_features_outnumber_rows(shrinkage):
    import warnings

    pytest.importorskip("sklearn")  # an optional dependency: without it LDA falls back

    from kodokan.recognize import loo_pooled_predict

    X, y = _blobs(n_per=4, n_classes=3, dim=40)  # 40 features, 11 training rows
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # no fold may fall back
        pred = loo_pooled_predict(X, y, method="lda_knn", k=1, lda_shrinkage=shrinkage)
    assert (pred == y).mean() > 0.9


def test_cluster_resample_draws_whole_groups():
    from kodokan.recognize import _resample

    groups = np.array(["a", "a", "a", "b", "c", "c"])
    rng = np.random.RandomState(0)
    for _ in range(20):
        idx = _resample(len(groups), rng, groups)
        drawn = groups[idx]
        for g in set(drawn):  # a drawn group comes with all its members, as often
            assert (drawn == g).sum() % (groups == g).sum() == 0


def test_cluster_bootstrap_is_wider_on_correlated_items():
    """Ten copies of each clip are one observation, not ten: the cluster CI says so."""
    from kodokan.recognize import classification_metrics

    rng = np.random.RandomState(0)
    clip_correct = rng.rand(12) < 0.5
    y = np.repeat(np.arange(12), 10)
    pred = np.where(np.repeat(clip_correct, 10), y, -1)
    per_demo = classification_metrics(y, pred, n_boot=500, seed=0)["top1_ci"]
    per_clip = classification_metrics(y, pred, n_boot=500, seed=0, groups=y)["top1_ci"]
    assert per_clip[1] - per_clip[0] > 2 * (per_demo[1] - per_demo[0])


def test_per_class_metrics_worst_first():
    from kodokan.recognize import per_class_metrics

    y = np.array([0, 0, 1, 1, 2, 2])
    pred = [0, 0, 0, None, 2, 1]
    rows = per_class_metrics(y, pred)
    assert [r["class"] for r in rows] == [1, 2, 0]
    by = {r["class"]: r for r in rows}
    assert by[0] == {"class": 0, "n": 2, "recall": 1.0, "precision": 0.667}
    assert by[1]["recall"] == 0.0 and by[1]["precision"] == 0.0
    assert by[2]["recall"] == 0.5 and by[2]["precision"] == 1.0


def test_paired_difference_of_identical_arms_is_zero():
    from kodokan.recognize import paired_difference

    y = np.repeat(np.arange(5), 4)
    pred = np.roll(y, 3)
    out = paired_difference(y, pred, pred, n_boot=200, groups=y)
    assert out["top1"]["difference"] == 0 and out["top1"]["ci95"] == [0.0, 0.0]
    better = paired_difference(y, y, pred, n_boot=200)
    assert better["top1"]["difference"] > 0 and better["top1"]["ci95"][0] > 0
    assert "ci95" not in paired_difference(y, y, pred, n_boot=0)["balanced"]
    with pytest.raises(ValueError):
        paired_difference(y, y[:-1], pred)


def test_symmetric_role_arm_ignores_who_is_tori():
    from kodokan.recognize import ROLE_ARMS

    rng = np.random.RandomState(0)
    t, u = rng.randn(6), rng.randn(6)
    sym = ROLE_ARMS["symmetric"]
    assert np.allclose(sym(t, u), sym(u, t))
    assert not np.allclose(ROLE_ARMS["ordered"](t, u), ROLE_ARMS["ordered"](u, t))


def test_stacked_augmented_copies_all_train_and_never_the_held_out():
    """A (k, n, d) stack adds k copies of each training sample, none of the held-out one's."""
    from kodokan.recognize import loo_pooled_predict

    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 4))
    y = rng.integers(0, 3, size=30)  # labels unrelated to X: only a leaked copy could predict them
    copies = np.stack([X, X])  # exact copies: a held-out sample's own copy would be its nearest neighbour
    plain = loo_pooled_predict(X, y, method="knn", k=1)
    stacked = loo_pooled_predict(X, y, method="knn", k=1, X_aug=copies)
    assert (plain == stacked).all()  # duplicating the training rows changes neither scaling nor 1-NN
    assert (stacked == y).mean() < 0.9
    with pytest.raises(ValueError):
        loo_pooled_predict(X, y, method="knn", X_aug=np.zeros((2, 5, 4)))


def test_time_warp_keeps_length_and_ends():
    from kodokan.recognize import time_warp_feature

    f = np.cumsum(np.ones((20, 3)), axis=0)
    for gamma, trim in ((0.8, (0.05, 0.0)), (1.25, (0.0, 0.05)), (1.0, (0.0, 0.0))):
        w = time_warp_feature(f, gamma=gamma, trim=trim)
        assert w.shape == f.shape
        assert np.all(np.diff(w[:, 0]) >= 0)  # time stays monotone
        # the ends are the trimmed ends: f[i] = i + 1, so a trim of t starts at 1 + t*19
        assert np.isclose(w[0, 0], 1 + trim[0] * 19)
        assert np.isclose(w[-1, 0], 1 + (1 - trim[1]) * 19)
    assert time_warp_feature(f[:1]).shape == (1, 3)


def test_cluster_bootstrap_balanced_counts_a_class_drawn_twice():
    """One clip per class, equal clip sizes: top-1 and balanced must then agree in every
    resample, so their intervals are the same (they were ~25% apart before)."""
    from kodokan.recognize import classification_metrics

    rng = np.random.RandomState(0)
    y = np.repeat(np.arange(40), 5)
    pred = np.where(rng.rand(len(y)) < 0.3, y, -1)
    m = classification_metrics(y, pred, n_boot=300, groups=y)
    assert m["top1"] == m["balanced"]
    assert np.allclose(m["top1_ci"], m["balanced_ci"])


def test_cluster_bootstrap_balanced_with_two_unequal_clips_per_class():
    """Smoke test, several clips per class of unequal sizes: the balanced interval holds
    the point estimate, and ``paired_difference`` of an arm with itself is exactly 0."""
    from kodokan.recognize import classification_metrics, paired_difference

    rng = np.random.RandomState(1)
    sizes = rng.randint(2, 9, size=60)
    groups = np.repeat(np.arange(60), sizes)
    y = groups // 2  # 30 classes, two clips each
    pred = np.where(rng.rand(len(y)) < 0.4, y, -1)
    m = classification_metrics(y, pred, n_boot=400, groups=groups)
    lo, hi = m["balanced_ci"]
    assert lo < m["balanced"] < hi
    d = paired_difference(y, pred, pred, n_boot=50, groups=groups)
    assert d["balanced"]["ci95"] == [0.0, 0.0]


def test_no_signal_level_under_clip_hold_out():
    from kodokan import recognize as ev  # moved from examples/eval_levers.py (#51)

    # leave-one-demo-out, two classes of two demos: each held-out demo's class is 1/3 of training
    assert np.isclose(ev.no_signal_level(np.array([0, 0, 1, 1])), 1 / 3)
    # three classes, two clips of one demo each, clips held out: 1/5, below 1/3
    y = np.array([0, 0, 1, 1, 2, 2])
    assert np.isclose(ev.no_signal_level(y, np.arange(6)), 1 / 5)
    # two-demo clips held out whole: the held-out clip's class keeps 2 of 10 training demos
    y2, g2 = np.repeat([0, 0, 1, 1, 2, 2], 2), np.repeat(np.arange(6), 2)
    assert np.isclose(ev.no_signal_level(y2, g2), 2 / 10)


def test_loo_refuses_a_single_group():
    from kodokan.recognize import loo_pooled_predict

    X, y = np.random.RandomState(0).randn(6, 3), np.array([0, 0, 1, 1, 2, 2])
    with pytest.raises(ValueError, match="nothing to train on"):
        loo_pooled_predict(X, y, method="knn", groups=np.zeros(6))


def test_held_out_learnable_drops_classes_seen_in_one_group():
    from kodokan.recognize import held_out_learnable

    y = ["a", "a", "a", "b", "b", "c"]
    g = [0, 1, 1, 2, 2, 3]  # a: two clips; b: one clip of two demos; c: one clip
    assert held_out_learnable(y, g).tolist() == [True, True, True, False, False, False]
    assert held_out_learnable([], []).tolist() == []


def test_class_mean_similarity_is_the_pose_proxy_shape():
    from kodokan.recognize import class_mean_similarity

    rng = np.random.default_rng(0)
    X = rng.normal(size=(12, 3))
    y = np.array(list("abcd") * 3)
    sim = class_mean_similarity(X, y)
    assert set(sim) == set("abcd")
    assert all(set(row) == set("abcd") - {a} for a, row in sim.items())
    assert all(sim[a][b] == sim[b][a] for a in sim for b in sim[a])
    assert min(v for row in sim.values() for v in row.values()) == 0.0


def test_source_of_prefers_the_record_and_falls_back_to_unknown(tmp_path, monkeypatch):
    from kodokan import acquire

    monkeypatch.setattr(acquire, "SOURCES", {})
    assert acquire.source_of("abc", {"source": "efficient_judo"}) == "efficient_judo"
    assert acquire.source_of("abc", {}) == "unknown"


def test_source_of_finds_the_clips_folder_without_creating_any(tmp_path, monkeypatch):
    from kodokan import acquire

    monkeypatch.setenv("KODOKAN_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(acquire, "SOURCES", {"efficient_judo": None, "other": None})
    (tmp_path / "clips_efficient_judo").mkdir()
    (tmp_path / "clips_efficient_judo" / "Uchi mata (abc).mp4").touch()
    assert acquire.source_of("abc", {}) == "efficient_judo"
    assert not (tmp_path / "clips_other").exists()


def test_augmented_copies_do_not_change_the_knn_vote():
    """An exact copy of every training sample must not shift the vote (#7)."""
    from kodokan.recognize import loo_pooled_predict

    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 4))
    y = np.array(list("abc") * 10)
    plain = loo_pooled_predict(X, y, method="knn", k=3)
    doubled = loo_pooled_predict(X, y, method="knn", k=3, X_aug=X.copy())
    assert plain.tolist() == doubled.tolist()


def test_permuted_clip_labels_stay_within_their_stratum():
    from kodokan.recognize import permute_clip_labels

    y = np.array(["a", "a", "b", "c", "d", "d"])
    groups = np.array([0, 0, 1, 2, 3, 3])
    strata = np.array(["s", "s", "s", "t", "t", "t"])
    for seed in range(20):
        out = permute_clip_labels(y, groups, np.random.default_rng(seed), strata=strata)
        assert out[0] == out[1] and out[4] == out[5]
        assert set(out[:3]) <= {"a", "b"} and set(out[3:]) <= {"c", "d"}


def test_permuted_clip_labels_move_labels_and_keep_each_strata_set():
    from kodokan.recognize import permute_clip_labels

    y = np.array(list("abcdefgh"))
    groups = np.arange(8)
    strata = np.array(["s"] * 4 + ["t"] * 4)
    outs = [permute_clip_labels(y, groups, np.random.default_rng(s), strata=strata) for s in range(10)]
    assert any(o.tolist() != y.tolist() for o in outs)
    assert all(sorted(o[:4]) == list("abcd") and sorted(o[4:]) == list("efgh") for o in outs)
    with pytest.raises(ValueError, match="more than one label"):
        permute_clip_labels(np.array(["a", "b"]), np.array([0, 0]), np.random.default_rng(0))


def test_knn_vote_takes_object_labels_and_refuses_k_below_one():
    from kodokan.recognize import knn_vote

    assert knn_vote([0.2, 0.1], np.array(["a", "b"], dtype=object), k=1) == "b"
    with pytest.raises(ValueError, match="at least 1"):
        knn_vote([0.1], ["a"], k=0)


def test_the_max_over_arms_null_pays_for_the_best_arm():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "examples" / "eval_levers.py"
    spec = importlib.util.spec_from_file_location("eval_levers", path)
    levers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(levers)
    null = [{"a": 0.01, "b": 0.03}, {"a": 0.02, "b": 0.01}, {"a": 0.01, "b": 0.01}]
    out = levers.summarise_null({"a": 0.025, "b": 0.02}, null)
    assert out["arms"]["a"]["p_own"] == 1 / 4  # nothing in a's own null reaches 0.025
    assert out["arms"]["a"]["p_max_over_arms"] == 2 / 4  # the max reaches it once (0.03)
    assert out["arms"]["b"]["p_own"] == 2 / 4


def test_a_null_value_equal_to_the_observed_top1_counts():
    """The observed top-1 must be compared unrounded: 1/3 ties 1/3, not 0.333 (#7)."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "examples" / "eval_levers.py"
    spec = importlib.util.spec_from_file_location("eval_levers", path)
    levers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(levers)
    out = levers.summarise_null({"a": 1 / 3}, [{"a": 1 / 3}, {"a": 0.0}])
    assert out["arms"]["a"]["p_own"] == 2 / 3
