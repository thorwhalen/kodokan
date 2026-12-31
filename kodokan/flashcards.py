"""Technique-recognition learning game (app #6) — logic layer.

Help students learn to recognize/name throws. No throw-detection is needed (ground
truth is known): we generate multiple-choice problems from the clip library —
**name -> pick the video** or **video -> pick the name** — with *confusable*
distractors, log every response (timestamped, with the exact problem) for adaptive
learning, and score with confusion-aware weighting.

"Confusability" between techniques is a **pose-shape similarity** (closeness of their
mean pooled descriptors) — an honest proxy for visual confusability that does NOT
require a working recognizer (the cross-source recognizer is currently at chance). It
can be swapped for the model's confusion matrix once recognition generalizes.

This module is the (UI-agnostic) logic + storage; a web UI plugs into it later.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

PathLike = str | Path
MODES = ("name_to_video", "video_to_name")

# Playlist section-header entries (e.g. "足技 / Ashi-waza") are category names, not
# throws; their canonical keys are excluded from the quiz catalog.
DIVIDER_KEYS = frozenset(
    {
        "tewaza",
        "ashiwaza",
        "koshiwaza",
        "sutemiwaza",
        "masutemiwaza",
        "yokosutemiwaza",
        "nagewaza",
        "katamewaza",
        "osaekomiwaza",
        "shimewaza",
        "kansetsuwaza",
    }
)


@dataclass
class Problem:
    """One multiple-choice flashcard problem."""

    problem_id: str
    mode: str
    target_key: str
    prompt: dict  # {"name": str} or {"clip": {...}}
    choices: list[dict]  # each: {"key", "name", optionally "clip"}
    correct_index: int

    def is_correct(self, chosen_index: int) -> bool:
        return chosen_index == self.correct_index


# --------------------------------------------------------------------------- #
# Distractor / target selection (pure, seedable)
# --------------------------------------------------------------------------- #


def confusable_distractors(target_key, keys, *, n, similarity=None, rng=None) -> list:
    """Pick ``n`` distractor keys, preferring those most confusable with the target.

    The choice is learny's (:func:`learny.distractors.pick_distractors`): weighted by
    ``similarity``, uniform when it knows nothing of the target.
    """
    from learny.distractors import (
        pick_distractors,
    )  # not on PyPI: only the quiz needs it

    return pick_distractors(
        target_key, keys, n=n, similarity=similarity, rng=rng or random.Random()
    )


def make_problem(
    catalog: dict,
    target_key: str,
    *,
    mode: str = "video_to_name",
    n_choices: int = 4,
    similarity=None,
    rng: random.Random | None = None,
    clip_for=None,
) -> Problem:
    """Build a multiple-choice problem for ``target_key`` from a technique ``catalog``.

    ``catalog`` maps ``technique_key -> {"name": str, "clips": [clip dicts]}``.
    ``clip_for(key)`` returns a looping clip for a key (default: first clip); for
    ``name_to_video`` the choices are clips, for ``video_to_name`` they are names.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    rng = rng or random.Random()

    distractors = confusable_distractors(
        target_key, list(catalog), n=n_choices - 1, similarity=similarity, rng=rng
    )
    option_keys = distractors + [target_key]
    rng.shuffle(option_keys)
    return problem_from_keys(
        catalog,
        target_key,
        option_keys,
        mode=mode,
        clip_for=clip_for,
        problem_id=f"{mode}-{target_key}-{rng.randrange(10**9)}",
    )


def problem_from_keys(
    catalog: dict,
    target_key: str,
    option_keys: list[str],
    *,
    mode: str = "video_to_name",
    clip_for=None,
    problem_id: str,
) -> Problem:
    """Assemble a :class:`Problem` from an already-chosen, ordered option set.

    The seam between *choosing* (``make_problem``, or a ``learning.Strategy``) and
    *presenting*: whoever picks the options, the problem looks the same.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    clip_for = clip_for or (lambda k: (catalog[k].get("clips") or [None])[0])
    if mode == "video_to_name":
        prompt = {"clip": clip_for(target_key)}
        choices = [{"key": k, "name": catalog[k]["name"]} for k in option_keys]
    else:  # name_to_video
        prompt = {"name": catalog[target_key]["name"]}
        choices = [
            {"key": k, "name": catalog[k]["name"], "clip": clip_for(k)}
            for k in option_keys
        ]
    return Problem(
        problem_id=problem_id,
        mode=mode,
        target_key=target_key,
        prompt=prompt,
        choices=choices,
        correct_index=list(option_keys).index(target_key),
    )


# --------------------------------------------------------------------------- #
# Confusion-aware scoring + adaptive selection
# --------------------------------------------------------------------------- #


def score_response(
    correct_key: str, chosen_key: str, *, similarity=None, max_partial: float = 0.5
) -> float:
    """Confusion-weighted credit in [0, 1].

    Correct = 1.0. A wrong answer earns *partial* credit proportional to how confusable
    the chosen technique is with the correct one (an honest mistake between look-alike
    throws is penalized less than confusing two obviously different throws).
    """
    if chosen_key == correct_key:
        return 1.0
    sim = (similarity or {}).get(correct_key, {}).get(chosen_key, 0.0)
    return round(min(max_partial, max(0.0, float(sim)) * max_partial), 3)


def next_target(keys, history, *, focus=None, rng: random.Random | None = None) -> str:
    """Pick the next technique to quiz: unseen and often-missed (within ``focus``) first.

    Spaced-repetition-ish weight = (wrongs + 1) / (seen + 1): unseen -> 1, frequently
    wrong -> high, mastered -> low. ``history`` is a list of response dicts.
    """
    rng = rng or random.Random()
    cand = [k for k in keys if (not focus or k in focus)]
    if not cand:
        raise ValueError("no candidate techniques (empty focus set?)")
    weights = []
    for k in cand:
        seen = [h for h in history if h.get("target_key") == k]
        wrong = sum(1 for h in seen if not h.get("correct"))
        weights.append((wrong + 1) / (len(seen) + 1))
    return rng.choices(cand, weights)[0]


# --------------------------------------------------------------------------- #
# Response logging (dol store) + store-backed catalog/confusability
# --------------------------------------------------------------------------- #


def responses_store(directory: PathLike | None = None):
    """A dict-like JSON store of logged responses (per-user, timestamped)."""
    from dol import JsonFiles

    from kodokan.config import data_dir

    directory = str(directory or (data_dir() / "responses"))
    Path(directory).mkdir(parents=True, exist_ok=True)
    return JsonFiles(directory)


def log_response(
    problem: Problem,
    chosen_index: int,
    *,
    user: str = "default",
    store=None,
    similarity=None,
    timestamp: str | None = None,
    rendering: str | None = None,
) -> dict:
    """Record a response (datetime + exact problem + choice + correctness + score).

    ``rendering`` says how the question was drawn (learny's ``meta["rendering"]``); left out of
    the record when not given, never guessed.
    """
    store = store if store is not None else responses_store()
    ts = timestamp or datetime.now(timezone.utc).isoformat()
    chosen_key = problem.choices[chosen_index]["key"]
    rec = {
        "ts": ts,
        "user": user,
        "problem_id": problem.problem_id,
        "mode": problem.mode,
        "target_key": problem.target_key,
        "choice_keys": [c["key"] for c in problem.choices],
        "chosen_key": chosen_key,
        "correct": bool(problem.is_correct(chosen_index)),
        "score": score_response(problem.target_key, chosen_key, similarity=similarity),
        **({"rendering": rendering} if rendering is not None else {}),
    }
    store[f"{user}__{ts}.json".replace(":", "-")] = (
        rec  # filesystem-safe (no '/' subdir, no ':')
    )
    return rec


def build_catalog(
    *,
    min_two_person_frac: float | None = None,
    min_demo_s: float = 1.0,
    max_demos: int | None = None,
    segments=None,
):
    """Build ``{technique_key: {"name", "clips":[...]}}`` from the pose/segments stores.

    Aggregates all sources: each clip contributes its demo intervals (for looping media),
    so a technique present in several sources offers varied multiple-choice media.

    ``max_demos`` caps the demos kept per source video (``None``, the default, keeps every
    demo that passes the quality gate — #37: the store has 6–8 reps per video and all of
    them are worth showing). ``segments`` is the ``{video_id: record}`` mapping to read
    (default: :func:`kodokan.store.segments_store`).
    """
    from kodokan import store
    from kodokan.acquire import canonical_technique_key, source_of
    from kodokan.config import EVAL_MIN_TWO_PERSON_FRAC

    if min_two_person_frac is None:
        min_two_person_frac = EVAL_MIN_TWO_PERSON_FRAC
    ss = segments if segments is not None else store.segments_store()
    catalog: dict[str, dict] = {}
    for vid in ss:
        rec = ss[vid]
        # recompute the key from the title so the canonical rules (e.g. "Escapes"
        # merging) apply even to segments tagged before those rules existed.
        key = canonical_technique_key(rec.get("technique") or vid)
        if key in DIVIDER_KEYS:  # skip playlist section-header pseudo-entries
            continue
        # clean display name: romaji part, drop "- Demo" / "Escapes" production suffixes
        name = rec.get("technique", vid).split("/")[-1].strip()
        name = re.sub(r"\s*-\s*demo\b", "", name, flags=re.I)
        name = re.sub(r"\s+escapes?\b", "", name, flags=re.I).strip()
        demos = [
            d
            for d in rec.get("demos", [])
            if d.get("two_person_frac", 1.0) >= min_two_person_frac
            and (d["end_s"] - d["start_s"]) >= min_demo_s
        ]
        if not demos:
            continue
        entry = catalog.setdefault(key, {"name": name, "clips": []})
        entry["clips"].append(
            {
                "video_id": vid,
                "source": source_of(vid, rec),
                "source_url": rec.get("source_url"),
                "demos": [
                    {"start_s": d["start_s"], "end_s": d["end_s"]}
                    for d in demos[:max_demos]
                ],
            }
        )
    return catalog


#: Longest loop the web app shows, and the shortest demo it cuts a clip for (seconds).
WEBAPP_LOOP_MAX_S, WEBAPP_LOOP_MIN_S = 7.0, 1.5


def webapp_clip_segments(
    demos,
    *,
    max_reps: int | None = None,
    loop_max_s: float = WEBAPP_LOOP_MAX_S,
    loop_min_s: float = WEBAPP_LOOP_MIN_S,
) -> list[tuple[float, float]]:
    """The ``(start_s, dur_s)`` of each web-app clip cut from a source's *demos*.

    The SSOT for which demos become clips and how long each is: the clip generator cuts
    exactly these, and anything that names a clip (``clip_filename``) must use the same
    span, or it names a file that was never made (#62: demos longer than the cap).
    Demos shorter than ``loop_min_s`` are skipped and longer ones capped at ``loop_max_s``;
    if none qualify, the first demo yields one ``loop_max_s`` clip.

    >>> webapp_clip_segments([{"start_s": 1, "end_s": 10}, {"start_s": 20, "end_s": 21}])
    [(1.0, 7.0)]
    >>> webapp_clip_segments([{"start_s": 3, "end_s": 4}])
    [(3.0, 7.0)]
    """
    reps = []
    for d in demos:
        dur = d["end_s"] - d["start_s"]
        if dur >= loop_min_s:
            reps.append((float(d["start_s"]), min(dur, loop_max_s)))
        if max_reps is not None and len(reps) >= max_reps:
            break
    if not reps and demos:
        reps.append((float(demos[0]["start_s"]), loop_max_s))
    return reps


def clip_filename(video_id: str, start_s: float, dur_s: float) -> str:
    """The web-app clip file for one demo segment, named by the segment's IDENTITY.

    ``{video_id}_{start_ms}_{dur_ms}.mp4``: the name says which time span of which source it
    shows, so re-segmenting can never make an existing name show a different cut (#45) — a
    changed segment simply gets a new name. Positional names (``{vid}_3.mp4``) could.
    """
    return f"{video_id}_{round(start_s * 1000)}_{round(dur_s * 1000)}.mp4"


def build_model_confusability(
    catalog: dict | None = None,
    *,
    feature: str = "tori_angles_pos",
    method: str = "lda_knn",
    cross_source: bool = True,
    lda_shrinkage: float | str | None = "auto",
    mirror: bool = True,
) -> dict:
    """Technique×technique confusability from the recognizer's own leave-one-out confusions.

    Same shape as :func:`build_confusability`. Predictions are leave-one-clip-out
    (``cross_source``) or leave-one-sample-out. The classifier defaults are those of the
    best cross-source arm of #7 (shrinkage LDA, ``lda_shrinkage="auto"``, trained with
    mirrored copies, ``mirror``); the features here are the catalog's single-person
    ``feature``, not #7's two-person windows. On this harness its top-1 is barely above
    chance (2.7 % against a no-signal level of 0.7 %; the unregularised arm is consistent
    with chance); see ``examples/eval_confusability.py``.
    With ``cross_source``, as in #7, only techniques shown by at least two sources are
    kept (:func:`~kodokan.recognize.held_out_learnable` over sources): a technique from
    one clip or one source has no independent training sample when its clip is held
    out, so its confusions are forced, not learned. Techniques the model never confuses,
    or that were dropped, get no row entries: the quiz's distractor picker then falls
    back to random distractors for them (``learning.merge_similarity`` with the pose
    proxy fills them instead).
    """
    import numpy as np

    from kodokan.recognize import (
        held_out_learnable,
        loo_pooled_predict,
        similarity_from_confusion,
    )

    d = catalog_descriptors(catalog, feature=feature)
    y, groups = d["y"], d["groups"]
    keep = (
        held_out_learnable(y, d["sources"]) if cross_source else np.ones(len(y), bool)
    )
    if len(set(y[keep].tolist())) < 2:
        return {}
    preds = loo_pooled_predict(
        d["X"][keep],
        y[keep],
        method=method,
        groups=groups[keep] if cross_source else None,
        X_aug=d["X_mirror"][keep] if mirror else None,
        lda_shrinkage=lda_shrinkage if method == "lda_knn" else None,
    )
    return similarity_from_confusion(y[keep], preds)


def catalog_descriptors(
    catalog: dict | None = None, *, feature: str = "tori_angles_pos"
) -> dict:
    """Every usable demo of the catalog as pooled descriptors, for the recognizer.

    Returns ``{"X", "X_mirror", "y", "groups", "sources"}``: ``X`` and ``X_mirror``
    ``(n, d)`` (the demo and its horizontal mirror), ``y`` the technique keys, ``groups``
    the clip (``video_id``) and ``sources`` the clip's source of each demo. A demo with fewer than 4 usable frames is skipped;
    with none, ``X`` and ``X_mirror`` are ``(0, 0)``.
    """
    import numpy as np

    from kodokan import store
    from kodokan.recognize import demo_feature, mirror_feature, pooled_descriptor

    catalog = catalog or build_catalog()
    ps = store.pose_store()
    X, X_mirror, y, groups, sources = [], [], [], [], []
    for key, entry in catalog.items():
        for clip in entry["clips"]:
            if clip["video_id"] not in ps:
                continue
            seq = ps[clip["video_id"]]
            for d in clip["demos"]:
                f = demo_feature(seq, d["start_s"], d["end_s"], mode=feature)
                if len(f) >= 4:
                    X.append(pooled_descriptor(f))
                    X_mirror.append(pooled_descriptor(mirror_feature(f, mode=feature)))
                    y.append(key)
                    groups.append(clip["video_id"])
                    sources.append(clip.get("source", "unknown"))
    stack = lambda rows: np.stack(rows) if rows else np.zeros((0, 0))  # noqa: E731
    return {
        "X": stack(X),
        "X_mirror": stack(X_mirror),
        "y": np.array(y),
        "groups": np.array(groups),
        "sources": np.array(sources),
    }


def build_confusability(
    catalog: dict | None = None, *, feature: str = "tori_angles_pos"
) -> dict:
    """Technique×technique similarity (0..1) from mean pooled pose descriptors.

    ``similarity[a][b]`` high ⇒ techniques a, b look alike in pose-space (likely
    confusable for a learner). An honest, recognizer-free proxy; swap for the model's
    confusion matrix once cross-source recognition works.
    """
    import numpy as np

    from kodokan import store
    from kodokan.recognize import class_mean_similarity, demo_feature, pooled_descriptor

    catalog = catalog or build_catalog()
    ps = store.pose_store()
    X, y = [], []
    for key, entry in catalog.items():
        for clip in entry["clips"]:
            if clip["video_id"] not in ps:
                continue
            seq = ps[clip["video_id"]]
            for d in clip["demos"]:
                f = demo_feature(seq, d["start_s"], d["end_s"], mode=feature)
                if len(f) >= 4:
                    X.append(pooled_descriptor(f))
                    y.append(key)
    if len(set(y)) < 2:
        return {}
    return class_mean_similarity(np.stack(X), y)
