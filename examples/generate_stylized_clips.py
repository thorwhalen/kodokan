"""Regenerate the web-app clips with the chosen STYLIZED look (issue #39).

Pipeline per clip (one demo repetition of one throw):
  cut segment from the source video (no name-blur needed)
  -> B1 stylization           (cv2.stylization — painterly)
  -> person segmentation       (YOLO11-seg, MPS) → replace background with two FLAT colours
                               (wall/floor sampled per clip) — deletes ALL logos + burned-in text
  -> face transform            (insightface RetinaFace detection, gated to the person mask +
                               short hold; AnimeGANv2 face_paint on a context-padded crop,
                               composited into a feathered ellipse) — a cartoon face, not a blur
  -> head cover                (body keypoints + faces found any way up → ``head_regions``): every
                               head is blurred under its cartoon face, and so is any part of a
                               person that the keypoints do not account for

Run it AFTER ``generate_webapp_clips.py``: that cutter writes the catalog and plain clips; this
pass replaces every live clip not yet recorded in the face-privacy manifest with its stylized
version. Each clip is rendered into a staging dir beside the live clips (the app's DATA root,
never the app directory) and moved over its plain twin as soon as it is done, so the run is
resumable and the live dir never holds a half-written file. Filenames match, so throws.json /
catalog.json are unchanged. ``--restyle`` re-renders clips the manifest already covers.

A clip counts as stylized only when the manifest records it with the current head cover AND the
live file's sha256 matches the hash recorded when it was stylized — so a clip the cutter re-cut
plain (``--force``, or a deleted-and-regenerated file) is detected and re-stylized, never shipped
with real faces. ``covered_whole`` in the manifest is the share of a clip's frames with
fewer than two heads placed, where whoever is shown is blurred whole: look at it on a few clips before a full run.

  --check          exit 1 (listing them) if any catalog clip is not verifiably stylized —
                   run it before pushing clips to the server

Usage::
  KODOKAN_DATA_DIR=~/kodokan_data PYTHONPATH=<repo> python examples/generate_stylized_clips.py [--limit N] [--only KEY] [--restyle] [--check]
"""

import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("YOLO_VERBOSE", "False")
os.environ.setdefault("GLOG_minloglevel", "3")
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))  # sibling example modules
# reuse the catalog iteration + source indexing + rep segmentation from the cutter
from generate_webapp_clips import (  # noqa: E402
    _APP_DATA_DIR, _index_videos, _rep_segments, APP_DIR, CLIPS_OUT, HEIGHT, MANIFEST,
)
from head_regions import head_cover  # noqa: E402
from kodokan import flashcards as fc  # noqa: E402

#: Rendered here, then moved over the live clip (same filesystem → atomic ``os.replace``).
STAGE_DIR = _APP_DATA_DIR / "clips_stylizing"
ANIMEGAN = Path.home() / "kodokan_data" / "style_models" / "face_paint_512_v2_0.onnx"
FF = "/opt/homebrew/bin/ffmpeg"
DEVICE = "mps"
ORT_PROVIDERS = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
# Whether to add a soft blur ON TOP of the AnimeGAN cartoon face (throws only; pins always blur).
# On by default: every live throw clip in the manifest is anime+blur, so new clips must match;
# set BLUR_ANIME_FACES=0 for anime-only. The per-clip record of which treatment each clip got
# lives in the manifest below. See ADR misc/docs/adr-video-face-privacy.md.
BLUR_ANIME_FACES = os.environ.get("BLUR_ANIME_FACES", "1") == "1"
#: How heads are found, recorded per clip in the manifest. A clip recorded with another value (or
#: none) is made again.
HEAD_COVER = "keypoints"
#: Tori and uke. A frame where fewer heads are placed shows both of them blurred whole.
N_PEOPLE = 2


# --------------------------------------------------------------------------- #
# models (loaded once)
# --------------------------------------------------------------------------- #

def _load_models():
    from kodokan.pose import _import_yolo, _make_rtmlib_estimator

    # via _import_yolo so a missing ultralytics reports the `track` extra and its
    # AGPL terms, rather than a bare ModuleNotFoundError
    YOLO = _import_yolo("the person-detection step of generate_stylized_clips")
    import onnxruntime as ort
    from insightface.app import FaceAnalysis

    seg = YOLO("yolo11n-seg.pt")
    anime = ort.InferenceSession(str(ANIMEGAN), providers=ORT_PROVIDERS)
    det = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=ORT_PROVIDERS)
    det.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.35)  # lower → catch small/turned faces
    pose = _make_rtmlib_estimator(device="cpu", mode="balanced")
    return seg, anime, det, pose


# --------------------------------------------------------------------------- #
# per-frame ops
# --------------------------------------------------------------------------- #

def _b1(frame):
    # cv2.stylization is the per-frame bottleneck after AnimeGAN; run it at half resolution
    # and upscale — the painterly/edge-aware look is smooth, so the difference is invisible.
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.stylization(small, sigma_s=60, sigma_r=0.45), (w, h), interpolation=cv2.INTER_LINEAR)


def _person_instances(fr, seg):
    """Return (union_mask, [per-judoka instance masks]) — per-instance, so that a judoka whose
    head is not placed can be covered whole."""
    r = seg.predict(fr, classes=[0], device=DEVICE, verbose=False)[0]
    h, w = fr.shape[:2]
    if r.masks is None:
        z = np.zeros((h, w), np.uint8)
        return z, []
    inst = [cv2.resize((m > 0.5).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            for m in r.masks.data.cpu().numpy()]
    union = np.clip(np.sum(inst, axis=0), 0, 1).astype(np.uint8) if inst else np.zeros((h, w), np.uint8)
    return union, inst


def _flat_bg(frames, seg):
    """Two flat colours (wall top / floor bottom) from the non-person pixels, split at the
    row of largest vertical colour change."""
    h, w = frames[0].shape[:2]
    acc = np.zeros((h, w, 3), np.float32)
    cnt = np.zeros((h, w), np.float32)
    for i in np.linspace(0, len(frames) - 1, min(8, len(frames))).astype(int):
        bgm = _person_instances(frames[i], seg)[0] == 0
        acc[bgm] += frames[i][bgm]
        cnt[bgm] += 1
    cnt[cnt == 0] = 1
    bg = acc / cnt[..., None]
    rowcol = np.median(bg, axis=1)
    lo, hi = int(h * 0.30), int(h * 0.78)
    hy = lo + int(np.argmax(np.linalg.norm(np.diff(rowcol, axis=0), axis=1)[lo:hi]))
    wall = np.median(rowcol[int(h * 0.05):int(h * 0.25)], axis=0)
    floor = np.median(rowcol[int(h * 0.82):int(h * 0.97)], axis=0)
    flat = np.empty((h, w, 3), np.float32)
    flat[:hy] = wall
    flat[hy:] = floor
    return flat.astype(np.uint8)


def _faces(det, seg, fr, pm):
    """RetinaFace boxes, gated to the (dilated) person mask (drops empty-bg false positives)."""
    h, w = fr.shape[:2]
    big = cv2.dilate(pm, np.ones((25, 25), np.uint8))
    out = []
    for f in det.get(fr):
        x0, y0, x1, y1 = f.bbox.astype(int)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        if 0 <= cy < h and 0 <= cx < w and big[cy, cx]:
            out.append((x0, y0, x1, y1))
    return out


def _faces_any_way_up(det, seg, fr, pm, upright=None):
    """The boxes of :func:`_faces` on the frame (or ``upright``, when they are known) and on its
    three quarter turns, in frame coordinates: the detector is made for upright faces, and a
    judoka may be lying or upside down."""
    h, w = fr.shape[:2]
    back = (  # a point of the frame after k quarter turns (np.rot90) → where it was
        lambda x, y: (x, y),
        lambda x, y: (w - y, x),
        lambda x, y: (w - x, h - y),
        lambda x, y: (y, h - x),
    )
    out = []
    for k, undo in enumerate(back):
        if k == 0 and upright is not None:
            out += upright
            continue
        turned = np.ascontiguousarray(np.rot90(fr, k)), np.ascontiguousarray(np.rot90(pm, k))
        for x0, y0, x1, y1 in _faces(det, seg, *turned):
            (ax, ay), (bx, by) = undo(x0, y0), undo(x1, y1)
            out.append((min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)))
    return out


def _anime_face(anime):
    iname = anime.get_inputs()[0].name

    def run(bgr):
        rgb = cv2.cvtColor(cv2.resize(bgr, (512, 512)), cv2.COLOR_BGR2RGB).astype(np.float32)
        x = (rgb / 127.5 - 1.0).transpose(2, 0, 1)[None]
        y = anime.run(None, {iname: x})[0][0]
        return cv2.cvtColor(((y.transpose(1, 2, 0) + 1.0) * 127.5).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    return run


def _ellipse(shape, box, pad=0.12, feather=0.14):
    h, w = shape
    x0, y0, x1, y1 = box
    m = np.zeros((h, w), np.float32)
    cv2.ellipse(m, ((x0 + x1) // 2, (y0 + y1) // 2),
                (int((x1 - x0) / 2 * (1 + pad)), int((y1 - y0) / 2 * (1 + pad))), 0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(m, (0, 0), max(1.0, feather * (x1 - x0)))


def _clamp(box, w, h, pad):
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    return (max(0, int(x0 - bw * pad)), max(0, int(y0 - bh * pad)),
            min(w, int(x1 + bw * pad)), min(h, int(y1 + bh * pad)))


# --------------------------------------------------------------------------- #
# one clip
# --------------------------------------------------------------------------- #

def _read(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, fps


def _blur_bands(comp, bands, h, w, faces=()):
    """Feathered strong blur over the given float mask region, stronger for large ``faces``."""
    if bands.max() <= 0:
        return comp
    m = cv2.GaussianBlur(bands, (0, 0), 4)[..., None]
    widest = max((x1 - x0 for x0, _, x1, _ in faces), default=0)
    k = max(9, int(max(min(h, w) * 0.05, widest * 0.6)) | 1)
    return (comp * (1 - m) + cv2.GaussianBlur(comp, (k, k), 0) * m).astype(np.uint8)


def _hide(comp, mask, sigma):
    """Blur the pixels of ``mask`` with ``sigma``; the soft edge lies outside of it."""
    if not mask.any():
        return comp
    feather = 3
    wide = cv2.dilate(mask.astype(np.uint8), np.ones((6 * feather + 1,) * 2, np.uint8))
    m = cv2.GaussianBlur(wide.astype(np.float32), (0, 0), feather)[..., None]
    return (comp * (1 - m) + cv2.GaussianBlur(comp, (0, 0), max(4.0, sigma)) * m).astype(np.uint8)


def process_clip(models, src_video, start, dur, out_path, mode="animegan"):
    """Write the stylized clip and return what the manifest records about it, None without frames."""
    seg, anime_sess, det, pose = models
    anime = _anime_face(anime_sess)
    tmp = str(out_path) + ".src.mp4"
    subprocess.run([FF, "-y", "-ss", f"{start:.2f}", "-t", f"{dur:.2f}", "-i", str(src_video),
                    "-an", "-vf", f"scale=-2:{HEIGHT}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "20", "-preset", "veryfast", tmp],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    frames, fps = _read(tmp)
    os.remove(tmp)
    if not frames:
        return None
    h, w = frames[0].shape[:2]
    flat = _flat_bg(frames, seg)
    ker = np.ones((7, 7), np.uint8)
    proc = subprocess.Popen(
        [FF, "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps}",
         "-i", "-", "-an", "-c:v", "libx264", "-profile:v", "main", "-pix_fmt", "yuv420p",
         "-crf", "27", "-preset", "veryfast", "-movflags", "+faststart", str(out_path)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    # AnimeGAN is ~0.6 s/face — far too slow per-frame. Run it only every ANIME_EVERY frames per
    # face SLOT (faces sorted left→right; ≤2 judoka) and reuse the cached anime tile (resized to
    # the current tracked box) in between. Seg/detect are cheap (~40 ms) but still subsampled.
    ANIME_EVERY, SEG_EVERY = 12, 2  # AnimeGAN cached per slot; seg subsampled. Detect EVERY frame
    slot_cache = {}  # slot -> (anime_bgr_tile, age)
    pm, insts = None, []
    faces, hold = [], 0
    n_whole = 0  # frames with fewer heads placed than people, blurred whole
    for fi, f in enumerate(frames):
        if pm is None or fi % SEG_EVERY == 0:
            union, insts = _person_instances(f, seg)
            pm = cv2.morphologyEx(union, cv2.MORPH_CLOSE, ker)
        pmf = cv2.GaussianBlur(pm.astype(np.float32), (0, 0), 2)[..., None]
        comp = (_b1(f) * pmf + flat * (1 - pmf)).astype(np.uint8)

        # Every frame: a head moves too far in two. The cartoon face goes on top of the blur, so
        # that its soft rim shows no more of the head than the blur does.
        d = _faces(det, seg, f, pm)
        cover = head_cover(insts, pose(f), _faces_any_way_up(det, seg, f, pm, upright=d),
                           shape=(h, w), n_people=N_PEOPLE, area=pm)
        n_whole += cover.n_heads < N_PEOPLE
        comp = _hide(comp, cover.mask, cover.sigma)
        if mode == "blur":  # close ground techniques (katame-waza): no cartoon face
            proc.stdin.write(np.ascontiguousarray(comp).tobytes())
            continue

        if d:
            faces, hold = d, 0
        elif hold < 6:
            hold += 1
        else:
            faces = []
        anime_cov = np.zeros((h, w), np.float32)  # where a face got AnimeGAN'd this frame
        for slot, box in enumerate(sorted(faces, key=lambda b: b[0])):
            cx0, cy0, cx1, cy1 = _clamp(box, w, h, 0.6)
            if cx1 - cx0 < 8 or cy1 - cy0 < 8:
                continue
            tile, age = slot_cache.get(slot, (None, 999))
            if tile is None or age >= ANIME_EVERY:
                tile = anime(f[cy0:cy1, cx0:cx1])
                slot_cache[slot] = (tile, 0)
            else:
                slot_cache[slot] = (tile, age + 1)
            a = cv2.resize(tile, (cx1 - cx0, cy1 - cy0))
            ell = _ellipse((h, w), box)
            m = ell[cy0:cy1, cx0:cx1, None]
            comp[cy0:cy1, cx0:cx1] = (a * m + comp[cy0:cy1, cx0:cx1] * (1 - m)).astype(np.uint8)
            anime_cov = np.maximum(anime_cov, ell)
        if BLUR_ANIME_FACES:  # optional soft blur ON TOP of the anime face (privacy > residual id leak)
            comp = _blur_bands(comp, anime_cov, h, w, faces)
        proc.stdin.write(np.ascontiguousarray(comp).tobytes())
    proc.stdin.close()
    proc.wait()
    return {"covered_whole": round(n_whole / len(frames), 3)}


# --------------------------------------------------------------------------- #
# batch
# --------------------------------------------------------------------------- #

def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _is_stylized(manifest, name):
    """Recorded as stylized with the current head cover AND the live bytes are the ones made then."""
    rec = manifest["clips"].get(name)
    live = CLIPS_OUT / name
    return bool(rec and rec.get("head_cover") == HEAD_COVER and rec.get("sha256") and live.exists() and _sha256(live) == rec["sha256"])


def main():
    only = None
    limit = None
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
    if "--limit" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit") + 1])
    restyle = "--restyle" in sys.argv
    check = "--check" in sys.argv
    import json
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    vindex = _index_videos()
    catalog = fc.build_catalog()
    # Category decides the face treatment: nage-waza (has a category) → AnimeGAN cartoon face;
    # katame-waza pins (no category, overlapping heads) → head blur.
    throws = json.loads((APP_DIR / "data" / "throws.json").read_text())["throws"]
    def mode_for(key):
        return "animegan" if (throws.get(key, {}).get("category") or "").strip() else "blur"
    # Per-clip treatment record (SSOT for 'which clip got which face treatment'). See the ADR.
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"clips": {}}
    manifest.setdefault("clips", {})
    def flush_manifest():
        MANIFEST.write_text(json.dumps(manifest, indent=1))

    # build the work list (throw, video, rep) with the SAME names as the live clips
    work, already = [], 0
    for key, entry in catalog.items():
        if only and key != only:
            continue
        m = mode_for(key)
        for c in entry["clips"]:
            vid = c["video_id"]
            reps = _rep_segments(c.get("demos", []))
            if vid not in vindex or not reps:
                continue
            src_file, _ = vindex[vid]
            for i, (start, dur) in enumerate(reps, 1):
                name = fc.clip_filename(vid, start, dur)
                if restyle or not _is_stylized(manifest, name):
                    work.append((key, src_file, start, dur, STAGE_DIR / name, m))
                else:
                    already += 1

    if check:
        bad = [w[4].name for w in work]
        print(f"{already} clips verifiably stylized, {len(bad)} NOT: {bad[:20]}", flush=True)
        sys.exit(1 if bad else 0)
    if limit:
        work = work[:limit]
    total = len(work)
    print(f"{total} clips to stylize → {CLIPS_OUT}, {already} already stylized "
          f"(blur_anime={BLUR_ANIME_FACES})", flush=True)
    if not work:
        return
    models = _load_models()

    def record(name, key, m, made):
        manifest["clips"][name] = {"throw": key, "mode": m,
                                   "blur_anime": bool(BLUR_ANIME_FACES and m == "animegan"),
                                   "head_cover": HEAD_COVER, **made,
                                   "sha256": _sha256(CLIPS_OUT / name)}

    done = fail = 0
    skip = already
    t0 = time.time()
    for n, (key, src, start, dur, out, m) in enumerate(work, 1):
        try:
            made = process_clip(models, src, start, dur, out, m)
            ok = made is not None
            done += ok
            fail += (not ok)
            if ok:
                os.replace(out, CLIPS_OUT / out.name)  # the plain cut becomes the stylized one
                record(out.name, key, m, made)
        except Exception as e:  # noqa: BLE001 — keep the batch going; one bad clip shouldn't stop it
            fail += 1
            print(f"  ! {out.name} ({key}): {e}", flush=True)
        if n % 10 == 0 or n == total:
            flush_manifest()
            el = time.time() - t0
            rate = (done + fail) / el if el else 0
            print(f"  [{n}/{total}] done={done} skip={skip} fail={fail} "
                  f"| {rate:.2f} clip/s | eta {int((total - n) / rate / 60) if rate else '?'}m", flush=True)
    flush_manifest()
    print(f"\nDONE: {done} made, {skip} skipped, {fail} failed in {int((time.time()-t0)/60)}m", flush=True)


if __name__ == "__main__":
    main()
