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
    """A drawn person: its mask, its keypoints and where its head really is.

    ``off`` moves the head keypoints away from the head, in centimetres.
    """

    def __init__(self, *, at=(427, 240), head_at=None, scale=1.5, turn=0, conf=0.9, off=(0, 0)):
        a = np.deg2rad(turn)
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

        if head_at is not None:
            at = np.asarray(head_at) - HEAD @ rot.T * scale

        def put(p):
            return np.asarray(p, float) @ rot.T * scale + at

        pts = put(BODY)
        pts[:5] += np.asarray(off, float) @ rot.T * scale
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


@pytest.mark.parametrize("off", [(28, 0), (0, -20), (20, 20), (-30, 0)])
def test_the_head_is_covered_when_its_keypoints_lie_beside_it(hr, off):
    fig = Figure(off=off)
    assert cover(hr, fig).mask[fig.head].all()


def test_a_head_beside_a_raised_arm_is_covered_when_its_keypoints_are_off(hr):
    fig = Figure(off=(-25, 0))
    fig.pose[[8, 10], :2] = fig.pose[6, :2] + [[-20, -30], [-25, -70]]  # the arm crosses the head
    assert cover(hr, fig).mask[fig.head].all()


@pytest.mark.parametrize("lean", [0.3, 0.4, 0.5])
@pytest.mark.parametrize("off", [(25, 0), (0, -20), (-18, -18)])
def test_the_head_of_a_body_that_leans_to_the_camera(hr, lean, off):
    """The spine looks short, and the head is as near to the neck in the picture."""
    fig = Figure()
    hips = fig.pose[[11, 12], 1].mean()
    fig.pose[:, 1] = hips + (fig.pose[:, 1] - hips) * lean
    at = fig.pose[0, :2] + (0, -2)
    fig = bent(fig, at)
    fig.pose[7:11, :2] = fig.pose[[5, 6, 5, 6], :2] + (0, 8)  # arms folded
    fig.pose[:5, :2] += np.array(off) * 1.5
    assert cover(hr, fig).mask[disc(at, HEAD_R * 1.5)].mean() > 0.98


def bent(fig, to):
    """``fig`` with its head on ``to`` instead, and the keypoints where they were."""
    fig.mask &= ~fig.head
    fig.head = disc(to, HEAD_R * 1.5)
    fig.mask |= fig.head
    return fig


def test_one_person_does_not_explain_another(hr):
    """A head on somebody else's torso, whose own keypoints do not lead to it."""
    tori = Figure(at=(300, 240))
    uke = bent(Figure(at=(440, 240), turn=270), tori.torso_at)
    tori.mask &= ~uke.head
    c = cover(hr, tori, uke)
    assert c.n_heads == 2
    assert c.mask[uke.head].all()


def test_a_mask_of_nobody_known_is_covered_where_it_lies_on_a_torso(hr):
    seen = Figure()
    other = disc(seen.torso_at, 15)
    c = cover(hr, seen, masks=[seen.mask, other], n_people=1)
    assert c.mask[other].all()


def test_a_small_bystander_is_not_one_of_the_people(hr):
    tori, uke = Figure(at=(300, 240)), Figure(at=(330, 240), turn=90)
    spectator = Figure(at=(780, 60), scale=0.5)
    c = cover(hr, poses=[tori.pose, spectator.pose], n_people=2,
              masks=[tori.mask | uke.mask, spectator.mask])
    assert c.n_heads == 1
    assert c.mask[uke.head].all()


def test_one_body_with_two_heads_is_one_person(hr):
    fig, again = Figure(), Figure(off=(18, 0))
    c = cover(hr, poses=[fig.pose, again.pose], masks=[fig.mask], n_people=2)
    assert c.n_heads == 1
    assert c.mask[fig.mask].all()


def test_the_same_shoulders_are_one_person_whatever_the_hips(hr):
    tori, uke = Figure(at=(300, 240)), Figure(at=(330, 240), turn=90)
    again = tori.pose.copy()
    again[11:] = uke.pose[11:]
    again[:5, 0] += 15 * 1.5
    c = cover(hr, poses=[tori.pose, again], masks=[tori.mask | uke.mask], n_people=2)
    assert c.n_heads == 1
    assert c.mask[uke.head].all()


def test_the_same_hips_can_be_two_people(hr):
    """As in a hip throw."""
    c = cover(hr, Figure(), Figure(turn=90))
    assert c.n_heads == 2


def test_a_mask_with_only_some_of_the_keypoints_is_not_explained(hr):
    """Somebody lying across the legs of a person who stands."""
    seen = Figure()
    ys, _ = np.mgrid[: SHAPE[0], : SHAPE[1]]
    across = seen.mask & (ys > 290)
    c = cover(hr, seen, masks=[seen.mask, across], n_people=1)
    assert c.mask[across].all()


def test_a_pose_beside_every_mask_is_not_one_of_the_people(hr):
    fig, ghost = Figure(at=(200, 240)), Figure(at=(600, 240))
    c = cover(hr, poses=[fig.pose, ghost.pose], masks=[fig.mask], n_people=2)
    assert c.n_heads == 1
    assert c.mask[fig.mask].all()


def test_a_third_mask_around_both_people_does_not_hide_them(hr):
    figs = [Figure(at=(200, 240)), Figure(at=(600, 240))]
    masks = [f.mask for f in figs]
    c = cover(hr, *figs, masks=[*masks, masks[0] | masks[1]])
    for f in figs:
        assert c.mask[f.head].all()
        assert (f.mask & ~c.mask).sum() > 0.4 * f.mask.sum()


def test_only_what_lies_close_to_the_bones_shows(hr):
    fig = Figure()
    c = hr.head_cover([np.ones(SHAPE, bool)], [fig.pose], [], shape=SHAPE, n_people=1)
    for beside in ((52, -20), (-52, -20), (32, 40), (-32, 40)):  # centimetres from the hips
        assert c.mask[disc(np.array(beside) * 1.5 + (427, 240), 3)].all()


def test_a_doubtful_head_adds_a_region_of_its_own(hr):
    fig = Figure(conf=0.3)
    c = cover(hr, poses=[fig.pose], masks=[], n_people=1)
    assert c.mask[fig.head].all()


def test_without_head_keypoints_the_place_around_the_neck_is_hidden(hr):
    fig = Figure()
    fig.pose[:5, 2] = 0
    c = cover(hr, poses=[fig.pose], masks=[], n_people=1)
    assert c.mask[fig.head].all()


def test_a_face_box_hides_the_head_around_it(hr):
    c = cover(hr, poses=[], masks=[], faces=[(90, 85, 110, 115)], n_people=1)
    assert c.mask[disc((100, 100), 24)].all()


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_place_that_is_no_number_is_no_place(hr, bad):
    fig = Figure()
    fig.pose[:5, 0] = bad  # and the confidence says 0.9
    assert cover(hr, fig).mask[fig.mask].all()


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
    """Stands for the cartoon model: a white tile, or black and white ``stripes``."""

    def __init__(self, stripes=False):
        self.tile = np.ones((1, 3, 512, 512), np.float32)
        if stripes:
            self.tile[..., (np.arange(512) // 64) % 2 == 0] = -1

    def get_inputs(self):
        return [self]

    name = "x"

    def run(self, _, feed):
        return [self.tile]


def render(gsc, monkeypatch, models, frame, mode):
    """The frames ``process_clip`` writes for two copies of ``frame``, or for a list of frames."""
    written = []
    frames = frame if isinstance(frame, list) else [frame, frame]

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
    monkeypatch.setattr(gsc, "_read", lambda p: ([f.copy() for f in frames], 25.0))
    render.made = gsc.process_clip(models, "in.mp4", 0, 1, "out.mp4", mode)
    return [np.frombuffer(b, np.uint8).reshape(frames[0].shape) for b in written]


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


def both(gsc, monkeypatch, mode, *, poses=None, masks=None, faces=(), stripes=False):
    """Two standing people through the clip maker, and the first frame it writes."""
    figs = [Figure(at=(x, 260)) for x in (230, 620)]
    models = (FakeSeg([f.mask for f in figs] if masks is None else masks(figs)),
              FakeAnime(stripes),
              # the boxes lie in the frame as it is, not in its quarter turns
              FakeDetector(lambda fr: [FakeFace(*b) for b in faces] if fr.shape[1] == SHAPE[1]
                           and fr[0, 0, 0] == 20 and fr[0, -1, 0] != 20 else []),
              lambda frame: np.array([f.pose for f in figs] if poses is None else poses(figs)))
    return figs, render(gsc, monkeypatch, models, textured_frame(), mode)[0]


def face_box(fig, half=11):
    x, y = fig.pose[0, :2].astype(int)
    return (x - half, y - half, x + half, y + half)


def test_a_face_the_detector_finds_on_a_torso_is_blurred(gsc, monkeypatch):
    x, y = Figure(at=(230, 260)).torso_at
    _, out = both(gsc, monkeypatch, "blur", faces=[(x - 12, y - 12, x + 12, y + 12)])
    assert detail(out, disc((x, y), 12)) < 12


def test_two_people_in_one_mask_with_one_pose_do_not_show(gsc, monkeypatch):
    figs, out = both(gsc, monkeypatch, "blur", poses=lambda figs: [figs[0].pose],
                     masks=lambda figs: [figs[0].mask | figs[1].mask])
    assert render.made == {"covered_whole": 1.0}
    for f in figs:
        assert detail(out, f.mask) < 20


def test_the_share_of_frames_covered_whole_is_none_when_both_heads_are_placed(gsc, monkeypatch):
    both(gsc, monkeypatch, "blur")
    assert render.made == {"covered_whole": 0.0}


def test_a_head_without_a_face_box_is_blurred_when_the_other_has_one(gsc, monkeypatch):
    first = Figure(at=(230, 260))
    figs, out = both(gsc, monkeypatch, "animegan", faces=[face_box(first)])
    assert detail(out, figs[1].head) < 20


def test_the_cartoon_face_lies_on_top_of_the_blur(gsc, monkeypatch):
    first = Figure(at=(230, 260))
    figs, out = both(gsc, monkeypatch, "animegan", faces=[face_box(first)])
    middle = disc(figs[0].pose[0, :2], 5)
    assert out[..., 0][middle].mean() > 200  # the white tile
    assert detail(out, figs[0].head & ~disc(figs[0].pose[0, :2], 17)) < 20  # around it


def test_the_cartoon_face_is_blurred_too(gsc, monkeypatch):
    first = Figure(at=(230, 260))
    seen = {}
    for blur in (True, False):
        monkeypatch.setattr(gsc, "BLUR_ANIME_FACES", blur)
        figs, out = both(gsc, monkeypatch, "animegan", faces=[face_box(first)], stripes=True)
        seen[blur] = detail(out, disc(figs[0].pose[0, :2], 8))
    assert seen[True] < 0.7 * seen[False]


def test_the_cover_follows_a_head_that_moves_between_two_frames(gsc, monkeypatch):
    """The masks are those of the first frame of a pair, the keypoints are of every frame."""
    here, there = Figure(at=(230, 260)), Figure(at=(230, 340))
    other = Figure(at=(620, 260))
    assert disc(here.torso_at, 5)[there.head].any(), "the head must move onto the torso"
    frames = [textured_frame(), textured_frame()]
    frames[1][0, 0] = 255  # tells the second frame
    models = (FakeSeg([here.mask | there.mask, other.mask]), FakeAnime(), FakeDetector(),
              lambda f: np.array([(there if f[0, 0, 0] == 255 else here).pose, other.pose]))
    first, second = render(gsc, monkeypatch, models, frames, "blur")
    assert detail(first, here.head) < 12
    assert detail(second, there.head) < 12


def test_what_closing_the_masks_adds_is_covered_too(gsc, monkeypatch):
    seen = {}

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return head_cover(*args, **kwargs)

    head_cover = gsc.head_cover
    monkeypatch.setattr(gsc, "head_cover", spy)
    gap = (slice(200, 203), slice(None))

    def split(figs):
        masks = [f.mask.copy() for f in figs]
        for m in masks:
            m[gap] = False
        return masks

    figs, _ = both(gsc, monkeypatch, "blur", masks=split)
    assert seen["area"][gap][figs[0].mask[gap]].any()


def test_the_blur_is_whole_up_to_the_edge_of_the_mask(gsc):
    frame, mask = textured_frame(), disc((300, 200), 60)
    whole = gsc._hide(frame, np.ones(SHAPE, bool), 10)
    out = gsc._hide(frame, mask, 10)
    assert np.abs(out.astype(int) - whole)[mask].max() <= 12


def test_the_manifest_records_how_a_clip_was_made(gsc, tmp_path, monkeypatch):
    import json

    (tmp_path / "data").mkdir()
    (tmp_path / "live").mkdir()
    (tmp_path / "data" / "throws.json").write_text('{"throws": {}}')
    monkeypatch.setattr(gsc, "APP_DIR", tmp_path)
    monkeypatch.setattr(gsc, "STAGE_DIR", tmp_path / "stage")
    monkeypatch.setattr(gsc, "CLIPS_OUT", tmp_path / "live")
    monkeypatch.setattr(gsc, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(gsc, "_index_videos", lambda: {"v": ("in.mp4", None)})
    monkeypatch.setattr(gsc, "_rep_segments", lambda demos: [(0.0, 1.0)])
    monkeypatch.setattr(gsc.fc, "build_catalog",
                        lambda: {"pin": {"clips": [{"video_id": "v"}]}})
    monkeypatch.setattr(gsc, "_load_models", lambda: None)
    monkeypatch.setattr(sys, "argv", ["generate_stylized_clips.py"])

    def make(models, src, start, dur, out, mode):
        out.write_bytes(b"clip")
        return {"covered_whole": 0.25}

    monkeypatch.setattr(gsc, "process_clip", make)
    gsc.main()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    ((name, rec),) = manifest["clips"].items()
    assert (rec["head_cover"], rec["covered_whole"]) == (gsc.HEAD_COVER, 0.25)
    assert gsc._is_stylized(manifest, name)


def test_the_blur_on_a_cartoon_face_grows_with_the_face(gsc):
    ys, xs = np.mgrid[: SHAPE[0], : SHAPE[1]]
    left = {}
    for width in (40, 240):
        stripes = np.repeat((((xs * 8 // width) % 2) * 200 + 20).astype(np.uint8)[..., None], 3, 2)
        face = (400 - width // 2, 240 - width // 2, 400 + width // 2, 240 + width // 2)
        out = gsc._blur_bands(stripes, np.ones(SHAPE, np.float32), *SHAPE, [face])
        left[width] = detail(out, disc((400, 240), width // 3))
    assert left[240] < 25 and left[40] < 40
