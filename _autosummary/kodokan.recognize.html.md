# kodokan.recognize

Learned-vs-DTW technique recognition experiments (data-appropriate, no GPU).

The feature bake-off showed DTW on hand-crafted angles can’t tell techniques apart.
This module tests whether the bottleneck is the *classifier*, the *features*, or
tori/uke *role inconsistency*, with leave-one-out CV on the small dataset:

- feature modes: `primary_angles` (baseline), `tori_angles` (role-consistent —
  tori picked as the person left standing), `tori_angles_pos`.
- methods: `dtw_1nn` (DTW nearest-neighbour), `pool_centroid` / `pool_knn`
  (temporal-pyramid pooled descriptor + nearest-centroid / kNN), and `pool_lda_knn`
  (LDA-reduced + kNN, if scikit-learn is available).

Everything is numpy (sklearn optional), appropriate for ~80 samples where deep nets
would overfit; the same harness scales to more techniques once more data is collected.

### Module Attributes

| [`TIME_WARPS`](#kodokan.recognize.TIME_WARPS)   | The (gamma, trim at start, trim at end) of each time-warped copy.                                                                                                                                                                |
|---------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`ROLE_ARMS`](#kodokan.recognize.ROLE_ARMS)    | How two people's *pooled* descriptors (tori's `t`, uke's `u`) become one: `tori` and `uke` alone, `ordered` (both, tori first: uses the role), and `symmetric` (mean and absolute difference: no role assignment can change it). |

### Functions

| [`class_mean_similarity`](#kodokan.recognize.class_mean_similarity)(X, y, \*[, decimals])        | `target -> {other: weight}` (0..1) from the distance between class-mean descriptors.                                                                                                         |
|-----------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`classification_metrics`](#kodokan.recognize.classification_metrics)(y_true, y_pred, \*[, ...])  | Top-1, balanced (macro-recall), majority-class baseline, n_classes, n.                                                                                                                       |
| [`confusion_pairs`](#kodokan.recognize.confusion_pairs)(y_true, y_pred, \*[, top])         | Most-frequent misclassifications as `{true, pred, count}` (off-diagonal).                                                                                                                    |
| [`demo_feature`](#kodokan.recognize.demo_feature)(pose_seq, start_s, end_s, \*, mode)   | Per-frame features for one demo under a role/feature mode.                                                                                                                                   |
| `dtw_1nn_accuracy`(feature_seqs, labels)                                                            |                                                                                                                                                                                              |
| [`dtw_1nn_predict`](#kodokan.recognize.dtw_1nn_predict)(feature_seqs, labels)              | Leave-one-out 1-NN by DTW distance; returns predicted label per item.                                                                                                                        |
| [`held_out_learnable`](#kodokan.recognize.held_out_learnable)(y, groups)                      | Boolean mask of the samples whose class is in at least two groups.                                                                                                                           |
| [`knn_vote`](#kodokan.recognize.knn_vote)(distances, labels, \*[, k, sources])      | The label voted by the `k` nearest neighbours, one vote per source sample.                                                                                                                   |
| [`loo_medoid_separability`](#kodokan.recognize.loo_medoid_separability)(feats_by_tech, \*, ...)    | Leak-free (leave-one-demo-out medoid) technique-separability report.                                                                                                                         |
| [`loo_pooled_predict`](#kodokan.recognize.loo_pooled_predict)(X, y, \*[, method, k, ...])     | Leave-one-out (or leave-one-GROUP-out) predictions; preprocessing fit on train only.                                                                                                         |
| [`mirror_feature`](#kodokan.recognize.mirror_feature)(feat, \*, mode)                     | Per-frame features of the horizontally mirrored demo, from [`demo_feature()`](#kodokan.recognize.demo_feature)'s.                                                                |
| [`no_signal_level`](#kodokan.recognize.no_signal_level)(y[, groups])                       | Expected top-1 of a guesser that ignores the features and draws a label with the training fold's class frequencies, under the same hold-out as the evaluation.                               |
| [`paired_bootstrap_separability`](#kodokan.recognize.paired_bootstrap_separability)(rows_a, rows_b, \*)  | 95% percentile-bootstrap CIs for A, B and the PAIRED difference A−B.                                                                                                                         |
| [`paired_difference`](#kodokan.recognize.paired_difference)(y_true, pred_a, pred_b, \*)      | Top-1 and balanced accuracy of A and B on the SAME items, and A − B with 95% CIs.                                                                                                            |
| [`per_class_metrics`](#kodokan.recognize.per_class_metrics)(y_true, y_pred)                  | One row per true class: `n`, `recall`, and `precision` (`None` if never predicted).                                                                                                          |
| [`permute_clip_labels`](#kodokan.recognize.permute_clip_labels)(y, groups, rng, \*[, strata])  | `y` with whole clips' labels permuted, for a permutation null.                                                                                                                               |
| [`person_feature`](#kodokan.recognize.person_feature)(kp, p)                              | `tori_angles_pos` per-frame features of person slot `p` of a `(F, P, 17, 3)` window.                                                                                                         |
| `pool_centroid_accuracy`(X, y)                                                                      |                                                                                                                                                                                              |
| `pool_knn_accuracy`(X, y[, k])                                                                      |                                                                                                                                                                                              |
| `pool_lda_knn_accuracy`(X, y[, k])                                                                  |                                                                                                                                                                                              |
| [`pooled_descriptor`](#kodokan.recognize.pooled_descriptor)(feat, \*[, levels])              | Temporal-pyramid pooled fixed-length descriptor (mean+std per segment).                                                                                                                      |
| [`roc_auc_distances`](#kodokan.recognize.roc_auc_distances)(genuine, impostor)               | Standard ROC-AUC for a *distance* score: `P(impostor > genuine)` (ties=0.5).                                                                                                                 |
| [`similarity_from_confusion`](#kodokan.recognize.similarity_from_confusion)(y_true, y_pred, \*)      | `target -> {other: weight}` (0..1) from a recognizer's confusions.                                                                                                                           |
| [`time_warp_feature`](#kodokan.recognize.time_warp_feature)(feat, \*[, gamma, trim])         | `feat` (frames x dims) with `trim` fractions cut from its ends and time bent by `gamma` (`> 1` lingers on the start, `< 1` on the end), linearly interpolated, keeping the number of frames. |
| [`tori_decision`](#kodokan.recognize.tori_decision)(pose_seq, start_s, end_s, \*[, ...]) | Tori (thrower) heuristic with a confidence margin and an abstain flag.                                                                                                                       |
| [`tori_decision_stats`](#kodokan.recognize.tori_decision_stats)(decisions)                     | Aggregate fall-back / abstain rates and median margin over decisions.                                                                                                                        |
| [`tori_index`](#kodokan.recognize.tori_index)(pose_seq, start_s, end_s)               | Heuristic tori slot (thin wrapper over [`tori_decision()`](#kodokan.recognize.tori_decision)).                                                                                    |

### Classes

| [`ToriDecision`](#kodokan.recognize.ToriDecision)(index, margin, fell_back, abstained)   | Outcome of the tori/uke role heuristic, with a confidence margin.   |
|------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------|

### kodokan.recognize.ROLE_ARMS *= {'ordered': <function <lambda>>, 'symmetric': <function <lambda>>, 'tori': <function <lambda>>, 'uke': <function <lambda>>}*

How two people’s *pooled* descriptors (tori’s `t`, uke’s `u`) become one:
`tori` and `uke` alone, `ordered` (both, tori first: uses the role), and
`symmetric` (mean and absolute difference: no role assignment can change it).

### kodokan.recognize.TIME_WARPS *= ((0.8, 0.05, 0.0), (1.25, 0.0, 0.05))*

The (gamma, trim at start, trim at end) of each time-warped copy.

### *class* kodokan.recognize.ToriDecision(index, margin, fell_back, abstained)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Outcome of the tori/uke role heuristic, with a confidence margin.

The “role-consistency is the dominant recognition lever” claim rests on this
heuristic, so — per the adversarial review — every call is now instrumented.

#### index

Chosen tori slot (always a usable slot, even when abstaining).

* **Type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

#### margin

Finish-frame hip-y separation between the two judoka in
*torso-length* units (how much lower uke’s hips sit than tori’s).
Larger = more confident; `nan` when the cue was unusable.

* **Type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

#### fell_back

The hip-y cue was unusable, so the most-present slot was used.

* **Type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

#### abstained

Low-confidence decision (`margin` below the abstain
threshold, or a fall-back) — the role label should not be trusted.

* **Type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### kodokan.recognize.class_mean_similarity(X, y, `*`, decimals=3)

`target -> {other: weight}` (0..1) from the distance between class-mean descriptors.

Each class is the mean of its rows of `X`; the means are z-scored per dimension and
a pair’s similarity is `1 - distance / max distance`. The recognizer-free pose
proxy (`flashcards.build_confusability` is this over the catalog), as a pure
function of `(X, y)` so a permutation null can rebuild it under shuffled labels.

```pycon
>>> X = [[0.0, 0.0], [0.0, 0.2], [1.0, 1.0], [5.0, 5.0]]
>>> sim = class_mean_similarity(X, ["a", "a", "b", "c"])
>>> sim["a"]["b"] > sim["a"]["c"], sim["a"]["c"]
(True, 0.0)
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### kodokan.recognize.classification_metrics(y_true, y_pred, `*`, n_boot=0, seed=0, groups=None)

Top-1, balanced (macro-recall), majority-class baseline, n_classes, n.

Pass `n_boot > 0` to add 95% percentile-bootstrap confidence intervals
(`top1_ci`/`balanced_ci`) — the rigor the review asked for, so small-n
accuracy differences aren’t over-read. Default `n_boot=0` is unchanged.

Pass `groups` (the source clip of each item) to resample whole clips instead of
single demos: demos cut from one clip are not independent, so the per-demo
bootstrap is too narrow. In a resample a class drawn twice counts twice in the
balanced mean (see `_top1_balanced()`). With `groups` the intervals hold the
trained models fixed: they reflect which clips were scored, not training variability.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### kodokan.recognize.confusion_pairs(y_true, y_pred, `*`, top=None)

Most-frequent misclassifications as `{true, pred, count}` (off-diagonal).

Per-class confusion that stays readable at many classes: instead of a dense
N×N matrix it returns only the non-zero true→pred error cells, sorted by
count. A `pred` of `-1` means an abstain/no-prediction.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### kodokan.recognize.demo_feature(pose_seq, start_s, end_s, `*`, mode)

Per-frame features for one demo under a role/feature mode.

* **Return type:**
  `ndarray`

### kodokan.recognize.dtw_1nn_predict(feature_seqs, labels)

Leave-one-out 1-NN by DTW distance; returns predicted label per item.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)

### kodokan.recognize.held_out_learnable(y, groups)

Boolean mask of the samples whose class is in at least two groups.

Under leave-one-group-out, a class seen in one group only has no training sample
when that group is held out, so its samples are always misclassified: their
“confusions” are forced, not learned, and would read as similarity to whatever the
model guessed. Keep only the samples a held-out fold can still get right.

```pycon
>>> held_out_learnable(["a", "a", "b", "b"], [0, 1, 2, 2]).tolist()
[True, True, False, False]
```

* **Return type:**
  `ndarray`

### kodokan.recognize.knn_vote(distances, labels, `*`, k=3, sources=None)

The label voted by the `k` nearest neighbours, one vote per source sample.

`sources[i]` names the sample row `i` was made from (an augmented copy shares its
original’s): only each source’s nearest row votes, so copies do not stack votes or
shrink the effective `k`. A tie goes to the tied label whose voter is nearest
(not to the label that sorts first).

```pycon
>>> d, y = [0.1, 0.2, 0.3, 0.4], ["b", "a", "a", "b"]
>>> knn_vote(d, y, k=2)  # one vote each: the nearest wins the tie
'b'
>>> knn_vote(d, y, k=3, sources=[0, 0, 1, 2])  # rows 0 and 1 are one source
'b'
```

### kodokan.recognize.loo_medoid_separability(feats_by_tech, `*`, distance, per_demo=False)

Leak-free (leave-one-demo-out medoid) technique-separability report.

The earlier feature bake-off built each technique’s medoid reference from
*all* its demos, including the one being tested — so genuine distances were
optimistically low and needed an ad-hoc self-zero filter. Here a held-out
demo’s GENUINE distance is measured to the medoid of its technique’s *other*
demos (true leave-one-out, no self-zero), and its IMPOSTOR distances to every
other technique’s medoid. Reports leave-one-out nearest-medoid accuracy and
the standard ROC-AUC ([`roc_auc_distances()`](#kodokan.recognize.roc_auc_distances)).

* **Parameters:**
  * **feats_by_tech** ([`list`](https://docs.python.org/3/builtins/stdtypes.html#list)) – per technique, a list of per-demo feature arrays.
  * **distance** – `(feat_a, feat_b) -> float` (e.g. normalized DTW).
  * **per_demo** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – also return `per_demo` — one `{tech, genuine, impostor, correct}`
    per held-out demo, in input order — so callers can bootstrap without
    recomputing distances (see [`paired_bootstrap_separability()`](#kodokan.recognize.paired_bootstrap_separability)).
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### kodokan.recognize.loo_pooled_predict(X, y, `*`, method='lda_knn', k=3, groups=None, X_aug=None, lda_shrinkage=None)

Leave-one-out (or leave-one-GROUP-out) predictions; preprocessing fit on train only.

If `groups` is given (e.g. source `video_id` per sample), each fold holds out ALL
samples of one group — i.e. **leave-one-clip-out**, which removes within-clip
leakage — and the fold’s standardisation and model are fit once for the whole
group. Otherwise it is plain leave-one-sample-out.

`X_aug` (same shape as `X`, row `j` an augmented copy of sample `j`, e.g. the
pooled [`mirror_feature()`](#kodokan.recognize.mirror_feature); or a stack of such copies, shape `(k, n, d)`) adds the
copies of the TRAIN-fold samples to each fold’s training set; a held-out sample’s own
copies (and its group’s) never train.

`lda_shrinkage` (`lda_knn` only): `None` for the unregularised LDA, or a
float / `"auto"` for a shrinkage LDA (`_make_lda()`). A fold whose LDA fails
(a singular fit) falls back to standardised kNN, and a warning counts such folds.

The kNN step ([`knn_vote()`](#kodokan.recognize.knn_vote)) takes the `k` nearest *source* samples: an
augmented copy and its original are one voter, so augmentation does not change the
effective `k`. A tied vote goes to the tied label with the nearest neighbour.

* **Return type:**
  `ndarray`

### kodokan.recognize.mirror_feature(feat, `*`, mode)

Per-frame features of the horizontally mirrored demo, from [`demo_feature()`](#kodokan.recognize.demo_feature)’s.

`mirror_feature(demo_feature(seq, ...), mode=m)` equals `demo_feature` of the
mirrored `seq` (tested), so mirrored training copies cost no pose estimation.

* **Return type:**
  `ndarray`

### kodokan.recognize.no_signal_level(y, groups=None)

Expected top-1 of a guesser that ignores the features and draws a label with the
training fold’s class frequencies, under the same hold-out as the evaluation.

Holding out a clip removes that clip’s demos, leaving its technique one training clip
against two for the others, so across sources this sits below `1 / n_classes`: it,
not the uniform guess, is the chance level.

```pycon
>>> round(float(no_signal_level(np.array([0, 0, 1, 1]), np.array([0, 1, 2, 3]))), 3)
0.333
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### kodokan.recognize.paired_bootstrap_separability(rows_a, rows_b, `*`, n_boot=2000, seed=0)

95% percentile-bootstrap CIs for A, B and the PAIRED difference A−B.

`rows_a`/`rows_b` are `per_demo` outputs of [`loo_medoid_separability()`](#kodokan.recognize.loo_medoid_separability)
over the SAME demos in the same order (e.g. two modalities on identical frames), so
each resample draws the same demos for both — the difference CI then reflects only
the modality, not which demos happened to be drawn. Distances are reused, not
recomputed. A difference CI that straddles 0 means “not distinguishable at this n”.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### kodokan.recognize.paired_difference(y_true, pred_a, pred_b, `*`, n_boot=2000, seed=0, groups=None)

Top-1 and balanced accuracy of A and B on the SAME items, and A − B with 95% CIs.

Each bootstrap draw resamples the items (or, with `groups`, whole clips) once and
scores both arms on it, so the interval of the difference reflects the arms, not
which demos were drawn. An interval that straddles 0 means “not distinguishable at
this n”. `n_boot=0` skips the intervals.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### kodokan.recognize.per_class_metrics(y_true, y_pred)

One row per true class: `n`, `recall`, and `precision` (`None` if never predicted).

Sorted worst first (lowest recall, then most demos), so the classes a lever leaves
behind are at the top. A `None` prediction counts as a miss.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### kodokan.recognize.permute_clip_labels(y, groups, rng, `*`, strata=None)

`y` with whole clips’ labels permuted, for a permutation null.

Every sample of a group (clip) keeps one label, and the clips’ labels are shuffled
among the clips of the same stratum (e.g. the source), so each label keeps its
number of clips per stratum. Assumes one label per group.

```pycon
>>> rng = np.random.default_rng(0)
>>> y = np.array(["a", "a", "b", "c"]); g = np.array([0, 0, 1, 2])
>>> out = permute_clip_labels(y, g, rng)
>>> bool(out[0] == out[1]), sorted(set(out.tolist())) == ["a", "b", "c"]
(True, True)
```

* **Return type:**
  `ndarray`

### kodokan.recognize.person_feature(kp, p)

`tori_angles_pos` per-frame features of person slot `p` of a `(F, P, 17, 3)` window.

* **Return type:**
  `ndarray`

### kodokan.recognize.pooled_descriptor(feat, `*`, levels=(1, 2, 4))

Temporal-pyramid pooled fixed-length descriptor (mean+std per segment).

* **Return type:**
  `ndarray`

### kodokan.recognize.roc_auc_distances(genuine, impostor)

Standard ROC-AUC for a *distance* score: `P(impostor > genuine)` (ties=0.5).

Equals the Mann–Whitney U statistic divided by `|genuine|·|impostor|` — the
“standard ROC-AUC” the review asked for (replacing the ad-hoc self-zero-dropping
estimate). Larger = better separation (impostor demos sit farther than genuine
ones). NaNs are dropped; returns `nan` if either side is empty.

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### kodokan.recognize.similarity_from_confusion(y_true, y_pred, `*`, symmetric=True)

`target -> {other: weight}` (0..1) from a recognizer’s confusions.

`weight` is the share of `target`’s samples predicted as `other` (off-diagonal
only; abstains and self-predictions are ignored). With `symmetric` (default) the
weight is the mean of both directions, so “a looks like b” implies “b looks like a”,
which suits distractor choice. Same shape as `flashcards.build_confusability`, so it
plugs into `Quiz(similarity=...)`.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### kodokan.recognize.time_warp_feature(feat, `*`, gamma=1.0, trim=(0.0, 0.0))

`feat` (frames x dims) with `trim` fractions cut from its ends and time bent by
`gamma` (`> 1` lingers on the start, `< 1` on the end), linearly interpolated,
keeping the number of frames.

```pycon
>>> f = np.arange(10.0)[:, None]
>>> bool(np.allclose(time_warp_feature(f), f))
True
>>> w = time_warp_feature(f, gamma=2.0).ravel()
>>> bool(w[0] == 0 and w[-1] == 9 and w[5] < 5)
True
```

* **Return type:**
  `ndarray`

### kodokan.recognize.tori_decision(pose_seq, start_s, end_s, `*`, abstain_margin=0.15)

Tori (thrower) heuristic with a confidence margin and an abstain flag.

Tori is the judoka whose hips stay highest (smallest image-y) over the last
third of the demo — uke has been thrown to the ground. The margin is the two
judoka’s finish hip-y separation in torso-length units; below
`abstain_margin` (or when the cue is unusable and we fall back to presence)
the role assignment is unreliable and `abstained` is set. See
[`tori_decision_stats()`](#kodokan.recognize.tori_decision_stats) for aggregate fall-back/abstain rates.

* **Return type:**
  [`ToriDecision`](#kodokan.recognize.ToriDecision)

### kodokan.recognize.tori_decision_stats(decisions)

Aggregate fall-back / abstain rates and median margin over decisions.

The instrumentation the review asked for: run this over every demo’s
[`tori_decision()`](#kodokan.recognize.tori_decision) to see how often the “dominant lever” heuristic is
actually confident vs. abstaining.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### kodokan.recognize.tori_index(pose_seq, start_s, end_s)

Heuristic tori slot (thin wrapper over [`tori_decision()`](#kodokan.recognize.tori_decision)).

Backward-compatible: returns just the chosen slot. Use [`tori_decision()`](#kodokan.recognize.tori_decision)
when you need the confidence margin / abstain flag.

* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)
