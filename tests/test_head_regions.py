"""The head cover of the stylized clips, on drawn figures (no video, no models)."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

EXAMPLES = str(Path(__file__).parents[1] / "examples")
SHAPE = (480, 854)

# A standing person in centimetres, y down, the middle of the hips at (0, 0). COCO-17 order.
BODY = np.array(
    [
        [0, -72], [-3, -75], [3, -75], [-7, -73], [7, -73],  # nose, eyes, ears
        [-19, -50], [19, -50], [-27, -23], [27, -23], [-30, 2], [30, 2],  # arms
        [-10, 0], [10, 0], [-12, 42], [12, 42], [-13, 84], [13, 84],  # legs
    ],
    dtype=float,
)
HEAD, HEAD_R = np.array([0.0, -74.0]), 12.0
BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16)]


@pytest.fixture(scope="module")
def hr():
    sys.path.insert(0, EXAMPLES)
    try:
        yield importlib.import_module("head_regions")
    finally:
        sys.path.remove(EXAMPLES)


def disc(at, r, shape=SHAPE):
    ys, xs = np.ogrid[: shape[0], : shape[1]]
    return (xs - at[0]) ** 2 + (ys - at[1]) ** 2 <= r * r


class Figure:
    """A drawn person: its mask, its keypoints and where its head really is."""

    def __init__(self, *, at=(427, 240), head_at=None, scale=1.5, turn=0, conf=0.9):
        a = np.deg2rad(turn)
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

        if head_at is not None:
            at = np.asarray(head_at) - HEAD @ rot.T * scale

        def put(p):
            return np.asarray(p, float) @ rot.T * scale + at

        pts = put(BODY)
        self.pose = np.c_[pts, np.full(17, conf)]
        self.head = disc(put(HEAD), HEAD_R * scale)
        assert self.head.any(), "the head must be in the picture"
        self.torso_at = put([0, -20]).astype(int)
        self.mask = self.head.copy()
        for p, q, r in [((0, -45), (0, 0), 20), *((BODY[i], BODY[j], 7) for i, j in BONES)]:
            for t in np.linspace(0, 1, 40):
                self.mask |= disc(put(np.asarray(p) * (1 - t) + np.asarray(q) * t), r * scale)


def cover(hr, *figures, poses=None, masks=None, faces=(), n_people=None):
    poses = [f.pose for f in figures] if poses is None else poses
    masks = [f.mask for f in figures] if masks is None else masks
    return hr.head_cover(masks, np.array(poses).reshape(-1, 17, 3), faces, shape=SHAPE,
                         n_people=len(figures) if n_people is None else n_people)


@pytest.mark.parametrize("turn", [0, 45, 90, 135, 180, 270])
def test_the_head_is_covered_and_the_torso_shows_whichever_way_the_body_lies(hr, turn):
    fig = Figure(turn=turn)
    c = cover(hr, fig)
    assert c.n_heads == 1
    assert c.mask[fig.head].all()
    x, y = fig.torso_at
    assert not c.mask[y, x]
    assert (fig.mask & ~c.mask).sum() > 0.4 * fig.mask.sum()


@pytest.mark.parametrize("turn", [0, 90, 180])
def test_a_close_up_gets_a_larger_region_and_a_stronger_blur(hr, turn):
    far = Figure(scale=1.2, turn=turn)
    near = Figure(scale=6, turn=turn, head_at=(427, 240))  # most of the body is out of the picture
    c_far, c_near = cover(hr, far), cover(hr, near)
    assert c_near.mask[near.head].all()
    assert c_near.sigma > 3 * c_far.sigma
    assert c_near.sigma >= 0.25 * HEAD_R * 6


def test_a_close_up_of_a_face_alone_is_placed_from_the_eyes_and_ears(hr):
    fig = Figure(head_at=(427, 240), scale=12)
    fig.pose[5:, 2] = 0.0  # nothing below the neck is in the picture
    c = cover(hr, fig)
    assert c.mask[fig.head].all()
    assert c.sigma >= 0.25 * HEAD_R * 12


def test_two_people_one_across_the_other(hr):
    top, under = Figure(turn=90), Figure(turn=180, at=(440, 250))
    c = cover(hr, top, under)
    assert c.n_heads == 2
    assert c.mask[top.head].all() and c.mask[under.head].all()


def test_a_person_without_a_pose_is_covered_whole(hr):
    seen, unseen = Figure(at=(200, 240)), Figure(at=(600, 240), turn=90)
    c = cover(hr, seen, unseen, poses=[seen.pose], n_people=1)
    assert c.mask[unseen.mask].all()
    x, y = seen.torso_at
    assert not c.mask[y, x]


def test_fewer_heads_than_people_covers_everybody_whole(hr):
    """Two people drawn as one mask, one pose: the second head could be anywhere in it."""
    top, under = Figure(turn=90), Figure(turn=180, at=(440, 250))
    both = top.mask | under.mask
    c = cover(hr, poses=[top.pose], masks=[both], n_people=2)
    assert c.n_heads == 1
    assert c.mask[both].all()


def test_one_person_found_twice_counts_once(hr):
    fig = Figure()
    c = cover(hr, poses=[fig.pose, fig.pose + [1, 1, 0]], masks=[fig.mask], n_people=2)
    assert c.n_heads == 1
    assert c.mask[fig.mask].all()


@pytest.mark.parametrize("conf", [0.0, 0.2, 0.45])
def test_a_doubtful_pose_shows_nothing(hr, conf):
    fig = Figure(conf=conf)
    c = cover(hr, fig)
    assert c.n_heads == 0
    assert c.mask[fig.mask].all()


def test_a_head_far_from_its_shoulders_is_not_trusted(hr):
    fig = Figure()
    fig.pose[:5, 1] += 200  # the head keypoints landed on the knees
    c = cover(hr, fig)
    assert c.mask[fig.mask].all()


def test_unsure_head_keypoints_cover_the_whole_person(hr):
    fig = Figure()
    fig.pose[:5, 2] = 0.05
    assert cover(hr, fig).mask[fig.mask].all()


def test_a_face_box_only_adds(hr):
    fig = Figure()
    x, y = fig.torso_at
    plain, more = cover(hr, fig), cover(hr, fig, faces=[(x - 10, y - 12, x + 10, y + 12)])
    assert more.mask[y, x] and not plain.mask[y, x]
    assert (more.mask | plain.mask == more.mask).all()
    assert more.n_heads == plain.n_heads


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_missing_keypoints_are_not_places(hr, bad):
    fig = Figure()
    fig.pose[:5] = bad
    assert cover(hr, fig).mask[fig.mask].all()


def test_nobody_in_the_frame(hr):
    c = cover(hr, poses=np.zeros((0, 17, 3)), masks=[], n_people=2)
    assert not c.mask.any() and c.sigma == 0


def test_what_is_drawn_beyond_the_masks_is_covered_too(hr):
    fig = Figure()
    extra = disc((100, 100), 20)
    c = hr.head_cover([fig.mask], [fig.pose], [], shape=SHAPE, n_people=1,
                      area=fig.mask | extra)
    assert c.mask[extra].all()


# --------------------------------------------------------------------------- #
# through the clip maker, with drawn frames and stand-ins for the models
# --------------------------------------------------------------------------- #


@pytest.fixture
def gsc(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    monkeypatch.setenv("KODOKAN_DATA_DIR", str(tmp_path))
    monkeypatch.syspath_prepend(EXAMPLES)
    names = ("generate_stylized_clips", "generate_webapp_clips")
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield importlib.import_module(names[0])
    for name in names:
        sys.modules.pop(name, None)


class FakeTensor:
    def __init__(self, a):
        self.a = a

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class FakeSeg:
    """Stands for the person segmentation: always the same masks."""

    def __init__(self, masks):
        self.masks = FakeMasks(masks) if masks else None

    def predict(self, frame, **kwargs):
        return [self]


class FakeMasks:
    def __init__(self, masks):
        self.data = FakeTensor(np.array(masks, np.float32))


class FakeFace:
    def __init__(self, *box):
        self.bbox = np.array(box, float)


class FakeDetector:
    def __init__(self, find=lambda frame: []):
        self.get = find


class FakeAnime:
    """Stands for the cartoon model: a flat grey tile."""

    def get_inputs(self):
        return [self]

    name = "x"

    def run(self, _, feed):
        return [np.zeros((1, 3, 512, 512), np.float32)]


def render(gsc, monkeypatch, models, frame, mode):
    """The frames ``process_clip`` writes for two copies of ``frame``."""
    written = []

    class Pipe:
        stdin = property(lambda self: self)
        write = staticmethod(written.append)

        def __init__(self, *a, **k):
            pass

        def close(self):
            pass

        def wait(self):
            pass

    monkeypatch.setattr(gsc.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(gsc.subprocess, "Popen", Pipe)
    monkeypatch.setattr(gsc.os, "remove", lambda p: None)
    monkeypatch.setattr(gsc, "_read", lambda p: ([frame.copy(), frame.copy()], 25.0))
    assert gsc.process_clip(models, "in.mp4", 0, 1, "out.mp4", mode)
    return [np.frombuffer(b, np.uint8).reshape(frame.shape) for b in written]


def textured_frame():
    """Blocks of 12 px, dark and light: detail the painterly pass keeps and a blur removes."""
    ys, xs = np.mgrid[: SHAPE[0], : SHAPE[1]]
    return np.repeat((((xs // 12 + ys // 12) % 2) * 200 + 20).astype(np.uint8)[..., None], 3, 2)


def detail(frame, where):
    return float(frame[..., 0][where].std())


@pytest.mark.parametrize("mode", ["blur", "animegan"])
@pytest.mark.parametrize("turns, scale", [((90, 90), 1.3), ((180, 0), 1.3), ((0, 0), 3.2)])
def test_a_rendered_clip_shows_the_bodies_and_no_head(gsc, monkeypatch, mode, turns, scale):
    figs = [Figure(at=(x, 260), scale=scale, turn=t) for x, t in zip((230, 620), turns)]
    models = (FakeSeg([f.mask for f in figs]), FakeAnime(), FakeDetector(),
              lambda frame: np.array([f.pose for f in figs]))
    frames = render(gsc, monkeypatch, models, textured_frame(), mode)
    assert len(frames) == 2
    for out in frames:
        for f in figs:
            x, y = f.torso_at
            assert detail(out, f.head) < 12
            assert detail(out, disc((x, y), 12)) > 40


def test_a_rendered_close_up_of_two_heads_shows_neither(gsc, monkeypatch):
    figs = [Figure(head_at=(x, 200), scale=6, turn=t) for x, t in ((260, 90), (560, 0))]
    models = (FakeSeg([f.mask for f in figs]), FakeAnime(), FakeDetector(),
              lambda frame: np.array([f.pose for f in figs]))
    for out in render(gsc, monkeypatch, models, textured_frame(), "blur"):
        for f in figs:
            assert detail(out, f.head) < 12


@pytest.mark.parametrize("mode", ["blur", "animegan"])
def test_a_rendered_clip_without_poses_shows_nobody(gsc, monkeypatch, mode):
    figs = [Figure(at=(230, 260), turn=90), Figure(at=(620, 260))]
    models = (FakeSeg([f.mask for f in figs]), FakeAnime(), FakeDetector(),
              lambda frame: np.zeros((0, 17, 3)))
    for out in render(gsc, monkeypatch, models, textured_frame(), mode):
        for f in figs:
            assert detail(out, f.mask) < 20


@pytest.mark.parametrize("turn", range(4))
def test_faces_are_found_whichever_way_up(gsc, turn):
    """A detector that only knows upright faces, and a face drawn at each quarter turn."""
    upright = np.zeros((*SHAPE, 3), np.uint8)
    upright[100:140, 200:230, 2] = 255  # the face
    upright[90:100, 200:230, 1] = 255  # its hair, above when upright

    def find(frame):
        ys, xs = np.where(frame[..., 2] > 0)
        hy, hx = np.where(frame[..., 1] > 0)
        if hy.max() >= ys.min():
            return []
        return [FakeFace(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)]

    frame = np.ascontiguousarray(np.rot90(upright, turn))
    everywhere = np.ones(frame.shape[:2], np.uint8)
    boxes = gsc._faces_any_way_up(FakeDetector(find), None, frame, everywhere)
    ys, xs = np.where(frame[..., 2] > 0)
    assert boxes == [(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)]


def test_a_clip_made_with_another_head_cover_is_made_again(gsc, tmp_path, monkeypatch):
    monkeypatch.setattr(gsc, "CLIPS_OUT", tmp_path)
    (tmp_path / "a.mp4").write_bytes(b"clip")
    rec = {"sha256": gsc._sha256(tmp_path / "a.mp4"), "mode": "blur"}
    assert not gsc._is_stylized({"clips": {"a.mp4": rec}}, "a.mp4")
    rec["head_cover"] = gsc.HEAD_COVER
    assert gsc._is_stylized({"clips": {"a.mp4": rec}}, "a.mp4")
