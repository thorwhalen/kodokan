# kodokan.flashcards

Technique-recognition learning game (app #6) — logic layer.

Help students learn to recognize/name throws. No throw-detection is needed (ground
truth is known): we generate multiple-choice problems from the clip library —
**name -> pick the video** or **video -> pick the name** — with *confusable*
distractors, log every response (timestamped, with the exact problem) for adaptive
learning, and score with confusion-aware weighting.

“Confusability” between techniques is a **pose-shape similarity** (closeness of their
mean pooled descriptors) — an honest proxy for visual confusability that does NOT
require a working recognizer (the cross-source recognizer is currently at chance). It
can be swapped for the model’s confusion matrix once recognition generalizes.

This module is the (UI-agnostic) logic + storage; a web UI plugs into it later.

### Module Attributes

| [`WEBAPP_LOOP_MAX_S`](#kodokan.flashcards.WEBAPP_LOOP_MAX_S)   | Longest loop the web app shows, and the shortest demo it cuts a clip for (seconds).   |
|----------------------------------------------------------------------|---------------------------------------------------------------------------------------|
| [`WEBAPP_LOOP_MIN_S`](#kodokan.flashcards.WEBAPP_LOOP_MIN_S)   | Longest loop the web app shows, and the shortest demo it cuts a clip for (seconds).   |

### Functions

| [`build_catalog`](#kodokan.flashcards.build_catalog)(\*[, min_two_person_frac, ...])      | Build `{technique_key: {"name", "clips":[...]}}` from the pose/segments stores.                                 |
|-----------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------|
| [`build_confusability`](#kodokan.flashcards.build_confusability)([catalog, feature])            | Technique×technique similarity (0..1) from mean pooled pose descriptors.                                        |
| [`build_model_confusability`](#kodokan.flashcards.build_model_confusability)([catalog, ...])          | Technique×technique confusability from the recognizer's own leave-one-out confusions.                           |
| [`catalog_descriptors`](#kodokan.flashcards.catalog_descriptors)([catalog, feature])            | Every usable demo of the catalog as pooled descriptors, for the recognizer.                                     |
| [`clip_filename`](#kodokan.flashcards.clip_filename)(video_id, start_s, dur_s)            | The web-app clip file for one demo segment, named by the segment's IDENTITY.                                    |
| [`confusable_distractors`](#kodokan.flashcards.confusable_distractors)(target_key, keys, \*, n)    | Pick `n` distractor keys, preferring those most confusable with the target.                                     |
| [`log_response`](#kodokan.flashcards.log_response)(problem, chosen_index, \*[, ...])     | Record a response (datetime + exact problem + choice + correctness + score).                                    |
| [`make_problem`](#kodokan.flashcards.make_problem)(catalog, target_key, \*[, mode, ...]) | Build a multiple-choice problem for `target_key` from a technique `catalog`.                                    |
| [`next_target`](#kodokan.flashcards.next_target)(keys, history, \*[, focus, rng])       | Pick the next technique to quiz: unseen and often-missed (within `focus`) first.                                |
| [`problem_from_keys`](#kodokan.flashcards.problem_from_keys)(catalog, target_key, ...)        | Assemble a [`Problem`](#kodokan.flashcards.Problem) from an already-chosen, ordered option set. |
| [`responses_store`](#kodokan.flashcards.responses_store)([directory])                       | A dict-like JSON store of logged responses (per-user, timestamped).                                             |
| [`score_response`](#kodokan.flashcards.score_response)(correct_key, chosen_key, \*[, ...]) | Confusion-weighted credit in [0, 1].                                                                            |
| [`webapp_clip_segments`](#kodokan.flashcards.webapp_clip_segments)(demos, \*[, max_reps, ...])   | The `(start_s, dur_s)` of each web-app clip cut from a source's *demos*.                                        |

### Classes

| [`Problem`](#kodokan.flashcards.Problem)(problem_id, mode, target_key, ...)   | One multiple-choice flashcard problem.   |
|-----------------------------------------------------------------------------------------------|------------------------------------------|

### *class* kodokan.flashcards.Problem(problem_id, mode, target_key, prompt, choices, correct_index)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One multiple-choice flashcard problem.

### kodokan.flashcards.WEBAPP_LOOP_MAX_S *= 7.0*

Longest loop the web app shows, and the shortest demo it cuts a clip for (seconds).

### kodokan.flashcards.WEBAPP_LOOP_MIN_S *= 1.5*

Longest loop the web app shows, and the shortest demo it cuts a clip for (seconds).

### kodokan.flashcards.build_catalog(`*`, min_two_person_frac=None, min_demo_s=1.0, max_demos=None, segments=None)

Build `{technique_key: {"name", "clips":[...]}}` from the pose/segments stores.

Aggregates all sources: each clip contributes its demo intervals (for looping media),
so a technique present in several sources offers varied multiple-choice media.

`max_demos` caps the demos kept per source video (`None`, the default, keeps every
demo that passes the quality gate — #37: the store has 6–8 reps per video and all of
them are worth showing). `segments` is the `{video_id: record}` mapping to read
(default: [`kodokan.store.segments_store()`](kodokan.store.html.md#kodokan.store.segments_store)).

### kodokan.flashcards.build_confusability(catalog=None, `*`, feature='tori_angles_pos')

Technique×technique similarity (0..1) from mean pooled pose descriptors.

`similarity[a][b]` high ⇒ techniques a, b look alike in pose-space (likely
confusable for a learner). An honest, recognizer-free proxy; swap for the model’s
confusion matrix once cross-source recognition works.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### kodokan.flashcards.build_model_confusability(catalog=None, `*`, feature='tori_angles_pos', method='lda_knn', cross_source=True, lda_shrinkage='auto', mirror=True)

Technique×technique confusability from the recognizer’s own leave-one-out confusions.

Same shape as [`build_confusability()`](#kodokan.flashcards.build_confusability). Predictions are leave-one-clip-out
(`cross_source`) or leave-one-sample-out. The classifier defaults are those of the
best cross-source arm of #7 (shrinkage LDA, `lda_shrinkage="auto"`, trained with
mirrored copies, `mirror`); the features here are the catalog’s single-person
`feature`, not #7’s two-person windows. On this harness its top-1 is barely above
chance (2.7 % against a no-signal level of 0.7 %; the unregularised arm is consistent
with chance); see `examples/eval_confusability.py`.
With `cross_source`, as in #7, only techniques shown by at least two sources are
kept ([`held_out_learnable()`](kodokan.recognize.html.md#kodokan.recognize.held_out_learnable) over sources): a technique from
one clip or one source has no independent training sample when its clip is held
out, so its confusions are forced, not learned. Techniques the model never confuses,
or that were dropped, get no row entries: the quiz’s distractor picker then falls
back to random distractors for them (`learning.merge_similarity` with the pose
proxy fills them instead).

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### kodokan.flashcards.catalog_descriptors(catalog=None, `*`, feature='tori_angles_pos')

Every usable demo of the catalog as pooled descriptors, for the recognizer.

Returns `{"X", "X_mirror", "y", "groups", "sources"}`: `X` and `X_mirror`
`(n, d)` (the demo and its horizontal mirror), `y` the technique keys, `groups`
the clip (`video_id`) and `sources` the clip’s source of each demo. A demo with fewer than 4 usable frames is skipped;
with none, `X` and `X_mirror` are `(0, 0)`.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### kodokan.flashcards.clip_filename(video_id, start_s, dur_s)

The web-app clip file for one demo segment, named by the segment’s IDENTITY.

`{video_id}_{start_ms}_{dur_ms}.mp4`: the name says which time span of which source it
shows, so re-segmenting can never make an existing name show a different cut (#45) — a
changed segment simply gets a new name. Positional names (`{vid}_3.mp4`) could.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### kodokan.flashcards.confusable_distractors(target_key, keys, `*`, n, similarity=None, rng=None)

Pick `n` distractor keys, preferring those most confusable with the target.

The choice is learny’s (`learny.distractors.pick_distractors()`): weighted by
`similarity`, uniform when it knows nothing of the target.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)

### kodokan.flashcards.log_response(problem, chosen_index, `*`, user='default', store=None, similarity=None, timestamp=None)

Record a response (datetime + exact problem + choice + correctness + score).

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### kodokan.flashcards.make_problem(catalog, target_key, `*`, mode='video_to_name', n_choices=4, similarity=None, rng=None, clip_for=None)

Build a multiple-choice problem for `target_key` from a technique `catalog`.

`catalog` maps `technique_key -> {"name": str, "clips": [clip dicts]}`.
`clip_for(key)` returns a looping clip for a key (default: first clip); for
`name_to_video` the choices are clips, for `video_to_name` they are names.

* **Return type:**
  [`Problem`](#kodokan.flashcards.Problem)

### kodokan.flashcards.next_target(keys, history, `*`, focus=None, rng=None)

Pick the next technique to quiz: unseen and often-missed (within `focus`) first.

Spaced-repetition-ish weight = (wrongs + 1) / (seen + 1): unseen -> 1, frequently
wrong -> high, mastered -> low. `history` is a list of response dicts.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### kodokan.flashcards.problem_from_keys(catalog, target_key, option_keys, `*`, mode='video_to_name', clip_for=None, problem_id)

Assemble a [`Problem`](#kodokan.flashcards.Problem) from an already-chosen, ordered option set.

The seam between *choosing* (`make_problem`, or a `learning.Strategy`) and
*presenting*: whoever picks the options, the problem looks the same.

* **Return type:**
  [`Problem`](#kodokan.flashcards.Problem)

### kodokan.flashcards.responses_store(directory=None)

A dict-like JSON store of logged responses (per-user, timestamped).

### kodokan.flashcards.score_response(correct_key, chosen_key, `*`, similarity=None, max_partial=0.5)

Confusion-weighted credit in [0, 1].

Correct = 1.0. A wrong answer earns *partial* credit proportional to how confusable
the chosen technique is with the correct one (an honest mistake between look-alike
throws is penalized less than confusing two obviously different throws).

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### kodokan.flashcards.webapp_clip_segments(demos, `*`, max_reps=None, loop_max_s=7.0, loop_min_s=1.5)

The `(start_s, dur_s)` of each web-app clip cut from a source’s *demos*.

The SSOT for which demos become clips and how long each is: the clip generator cuts
exactly these, and anything that names a clip (`clip_filename`) must use the same
span, or it names a file that was never made (#62: demos longer than the cap).
Demos shorter than `loop_min_s` are skipped and longer ones capped at `loop_max_s`;
if none qualify, the first demo yields one `loop_max_s` clip.

```pycon
>>> webapp_clip_segments([{"start_s": 1, "end_s": 10}, {"start_s": 20, "end_s": 21}])
[(1.0, 7.0)]
>>> webapp_clip_segments([{"start_s": 3, "end_s": 4}])
[(3.0, 7.0)]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`float`](https://docs.python.org/3/builtins/functions.html#float), [`float`](https://docs.python.org/3/builtins/functions.html#float)]]
