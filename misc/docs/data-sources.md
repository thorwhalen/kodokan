# Data sources for honest (cross-clip) technique recognition

The recognition validity blocker (issue #9, `adversarial-review.md`): our Kodokan-IJF
playlist has **one video per technique**, so within-clip leave-one-demo-out can't tell
"recognizes the throw" from "recognizes the video". We need **≥2 independent source clips
per technique** and **leave-one-CLIP-out** (group CV by source video). A research sweep
(arXiv / Papers-with-Code / HF / Kaggle / Zenodo / Google Dataset Search, incl. Japanese)
found:

## Key finding
- **No ready-made public dataset** has performer-diverse, Kodokan-named, skeleton judo
  throws. (Closest: `adenhaus/judo_throws` — HF, MIT, RGB, **4 throws**, but no source
  metadata; PLOS Kinect 3 throws / 24 judoka but raw joints unreleased; Tsukuba 781-throw
  corpus unreleased; otherwise wrestling/BJJ/MMA/taekwondo.)
- **A clean second instructional series EXISTS:** **"Efficient Judo — Demos: 67 Throws of
  Kodokan Judo"** (`PLwd8pJWYTk07K6hDg2_N-9xd31gUCsew7`) — a different London dojo, one
  single-throw real-human demo per technique, consistent hyphenated romaji titles.
  **Verified overlap with our set: 66 techniques** (the full Nage-waza; the unmatched are
  Katame-waza pins/chokes + category dividers, correctly absent).
- Third sources for gap-fill / a 3rd group: **Judo Canada Gokyo** playlist; **IJF
  competition DB** (different modality, all-rights-reserved).

## Calibration (what's achievable honestly)
Under cross-performer / group-aware splits, named-technique skeleton recognition in
combat sports is ~**0.80–0.87** (taekwondo viewpoint-agnostic 0.867; Open FSW wrestling
0.829). The 0.90–0.96 headlines come from within-clip / 2-athlete random splits — exactly
the leakage we're removing. Expect a fine-grained penalty as the throw vocabulary grows.
Named-judo-throw recognition is essentially **greenfield** (the only judo-video ML paper
does combat *phase*, not throws).

## Plan
1. **Acquire Efficient Judo as `source="efficient_judo"`** into its own clips dir (kept
   separate from the Kodokan source so each clip's source/technique are unambiguous).
2. Tag every clip with a **`technique_key`** (canonical romaji, e.g. `oguruma`,
   `deashiharai`) + **`source`**, so the same throw across sources shares a label while
   the **source video is the CV group**.
3. **Leave-one-CLIP-out** (group CV by `video_id`) over technique_keys present in ≥2
   sources → the first honest cross-source accuracy; compare to the within-clip upper bound.
4. Pilot quickly on `adenhaus/judo_throws` ∩ our set (ippon-seoi-nage, o-goshi, osoto-gari,
   uchi-mata) for a same-day 3-group check.

## How the clips are obtained, and under which terms

As of 27 December 2026.

This project holds no permission from the publishers of these videos, so it has none to pass on. Whether to download a source is your own decision, under YouTube's terms and the law where you are.

| `source` | playlist | YouTube channel |
|---|---|---|
| `kodokan_ijf` | [KODOKAN × IJF ACADEMY 100 Techniques](https://www.youtube.com/playlist?list=PLtz539PTepc16H2iu5F3Q3D7_He1EYlIQ) | [KODOKAN](https://www.youtube.com/@KODOKANJUDO) |
| `efficient_judo` | [Demos: 67 Throws of Kodokan Judo](https://www.youtube.com/playlist?list=PLwd8pJWYTk07K6hDg2_N-9xd31gUCsew7) | [Efficient Judo](https://www.youtube.com/@EfficientJudo) |

The Judo Canada playlist and the IJF competition database named above are candidates only: nothing here downloads them.

**How.** `kodokan.acquire` passes the playlist address to `yb`, which downloads with `yt-dlp` into the data folder outside the repository (`KODOKAN_DATA_DIR`, by default `~/kodokan_data`), with each video's address in an `.info.json` file beside it (the default). No video is downloaded on install or import: it takes an explicit call (`download_techniques`, `download_source`, or `examples/batch_pipeline.py --download`).

**Which terms.**

- [YouTube's Terms of Service](https://www.youtube.com/t/terms), "Permissions and Restrictions" (English version, read on 27 December 2026), do not allow users to "access, reproduce, download, distribute [...] or otherwise use any part of the Service or any Content" except as the service specifically permits, "with prior written permission from YouTube and, if applicable, the respective rights holders", or as applicable law permits. A separate clause restricts access by automated means, with exceptions for public search engines following robots.txt, YouTube's prior written permission, and applicable law.
- The videos belong to their rights holders. kodokan's MIT licence covers the code in this repository and gives no right to the videos.

**What ships with the package.** Code and documentation, including video ids and titles. No video, clip, pose file or trained model made from these sources is included. The scripts in `examples/` that cut and alter clips for a web app write them outside this repository; kodokan's licence does not cover those clips.
