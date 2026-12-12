"""Regression tests for face_swap_app/face_swap_utils.py.

dlib is not installed in the test environment, so it is stubbed and
_load_models is monkeypatched to return a fake detector/predictor;
cv2 is real, so the triangulation, warp and seamless-clone code runs
for real. Runnable with pytest or directly:
``python3 tests/test_face_swap_utils.py``.
"""

import math
import os
import sys
import types
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# face_swap_utils imports dlib at module level; stub it before the real
# module loads. test_app_helpers.py also stubs the utils module itself
# in sys.modules, so drop that stub first.
if "dlib" not in sys.modules:
    sys.modules["dlib"] = types.ModuleType("dlib")
sys.modules.pop("face_swap_utils", None)
sys.modules.pop("face_swap_app.face_swap_utils", None)

import face_swap_app.face_swap_utils as utils  # noqa: E402


class _FakePoint:
    def __init__(self, x, y):
        self.x, self.y = x, y


class _FakeShape:
    def __init__(self, points):
        self._points = points

    def part(self, n):
        x, y = self._points[n]
        return _FakePoint(x, y)


class _FakePredictor:
    """Returns the same 68 landmarks for any face."""

    def __init__(self, points):
        self._points = points
        self.faces = []

    def __call__(self, gray, face):
        self.faces.append(face)
        return _FakeShape(self._points)


class _FakeDetector:
    """Returns one queued result per call, so the two images can differ."""

    def __init__(self, results):
        self._results = list(results)

    def __call__(self, gray):
        return self._results.pop(0) if self._results else []


def _face_points(cx=100, cy=100):
    """68 distinct landmarks spread over a disc, like a real face."""
    points = []
    for n in range(68):
        angle = 2 * math.pi * n / 68
        radius = 25 + 15 * (n % 3)
        points.append(
            (int(cx + radius * math.cos(angle)), int(cy + radius * math.sin(angle)))
        )
    return points


def _write_solid_image(path, color_bgr, size=200):
    img = np.full((size, size, 3), color_bgr, np.uint8)
    assert cv2.imwrite(str(path), img)


def _fake_models(monkeypatch, points=None, detector_results=None):
    points = points if points is not None else _face_points()
    detector = _FakeDetector(
        detector_results if detector_results is not None else [[object()], [object()]]
    )
    predictor = _FakePredictor(points)
    monkeypatch.setattr(utils, "_load_models", lambda: (detector, predictor))
    return predictor


def test_triangle_indices_cover_the_face():
    triangles = utils._triangle_indices(_face_points())
    # A disc of 68 points triangulates into dozens of triangles, all
    # referencing real landmarks.
    assert len(triangles) > 10
    for triple in triangles:
        assert len(triple) == 3
        assert all(0 <= i < 68 for i in triple)
        assert len(set(triple)) == 3


def test_triangle_indices_reject_degenerate_points():
    # All 68 landmarks on one spot cannot be triangulated.
    assert utils._triangle_indices([(100, 100)] * 68) == []


def _write_textured_face_image(path):
    """First test photo: a blue scene with a textured red face.

    The face is a red disc with a dark-red grid, not a flat colour:
    seamlessClone's Poisson blend erases flat colours (zero gradient
    means the interior just takes the destination colour), so a flat
    red face would vanish from the result even when the swap works.
    Texture keeps the first face's red visible after blending.
    """
    img = np.full((200, 200, 3), (255, 0, 0), np.uint8)
    cv2.circle(img, (100, 100), 55, (0, 0, 255), -1)
    for x in range(50, 151, 15):
        cv2.line(img, (x, 45), (x, 155), (0, 0, 128), 3)
    for y in range(50, 151, 15):
        cv2.line(img, (45, y), (155, y), (0, 0, 128), 3)
    assert cv2.imwrite(str(path), img)


def test_swap_puts_first_faces_pixels_onto_second_photo(tmp_path, monkeypatch):
    # The first image carries a textured red face, the second is a
    # solid blue photo (BGR, PNG so no compression noise). A real swap
    # puts the first face onto the second photo: the face region must
    # pick up the first image's red while the background stays the
    # second photo's blue. The old implementation only masked the
    # first image, so its output was red everywhere with a black
    # background — this test fails on it.
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    output = tmp_path / "swapped.png"
    _write_textured_face_image(first)
    _write_solid_image(second, (255, 0, 0))
    _fake_models(monkeypatch)

    utils.face_swap(str(first), str(second), str(output))

    result = cv2.imread(str(output))
    assert result is not None
    assert result.shape == (200, 200, 3)
    # Inside the face: the first image's red survives the blend.
    for y, x in ((100, 100), (120, 120)):
        blue, green, red = (int(v) for v in result[y, x])
        assert red > 40, (y, x, blue, green, red)
    # Corner, outside the face hull: still the second photo's blue.
    blue, green, red = (int(v) for v in result[5, 5])
    assert blue > 200 and red < 20, (blue, green, red)


def test_swap_recreates_a_deleted_result_folder(tmp_path, monkeypatch):
    # The result folder is only created at import, so if it is deleted
    # while the server runs, imwrite used to return False and the swap
    # failed with "Could not write the swapped image" for a trivially
    # recoverable state. The output folder must be recreated on write.
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    output = tmp_path / "gone" / "nested" / "swapped.png"
    _write_textured_face_image(first)
    _write_solid_image(second, (255, 0, 0))
    _fake_models(monkeypatch)

    utils.face_swap(str(first), str(second), str(output))

    assert cv2.imread(str(output)) is not None


class _RecordingDetector:
    """Returns one face per call and records the gray image shapes."""

    def __init__(self):
        self.shapes = []

    def __call__(self, gray):
        self.shapes.append(gray.shape)
        return [object()]


def test_swap_applies_exif_orientation_before_detection(tmp_path, monkeypatch):
    # A portrait phone photo is stored landscape (240x200) with EXIF
    # Orientation 6 (rotate 90° CW); cv2.imread ignores the tag, so the
    # detector used to see a sideways face and report "No face
    # detected". The swap must see the upright 200x240 image instead.
    # The landmarks sit at (100, 100) with radius up to 55, so they
    # stay inside both the transposed photo and the square second
    # image — landmarks poking outside the frame make seamlessClone
    # fail on its own ROI check, which is not what this test is about.
    pytest.importorskip("PIL", reason="Pillow needed to write an EXIF test photo")
    from PIL import Image

    first = tmp_path / "first.jpg"
    second = tmp_path / "second.png"
    output = tmp_path / "swapped.png"
    photo = Image.new("RGB", (240, 200), (200, 30, 30))
    exif = Image.Exif()
    exif[0x0112] = 6
    photo.save(first, exif=exif)
    _write_solid_image(second, (255, 0, 0))
    detector = _RecordingDetector()
    predictor = _FakePredictor(_face_points())
    monkeypatch.setattr(utils, "_load_models", lambda: (detector, predictor))

    utils.face_swap(str(first), str(second), str(output))

    # First detector call is the EXIF photo: upright 200 wide x 240
    # high, not the stored 240x200. Second call is the plain PNG.
    assert detector.shapes == [(240, 200), (200, 200)]
    assert cv2.imread(str(output)) is not None


class _FakeRect:
    """Stand-in for a dlib rectangle, carrying only its area."""

    def __init__(self, area):
        self._area = area

    def area(self):
        return self._area


def test_swap_uses_the_largest_detected_face(tmp_path, monkeypatch):
    # dlib lists faces in no particular order: the swap must use the
    # most prominent (largest) face in each photo, not whichever came
    # first — the detector returns the big face second for the first
    # photo and first for the second.
    first = tmp_path / "first.jpg"
    second = tmp_path / "second.jpg"
    _write_solid_image(first, (0, 0, 255))
    _write_solid_image(second, (255, 0, 0))
    small = _FakeRect(100)
    big = _FakeRect(10000)
    predictor = _fake_models(
        monkeypatch, detector_results=[[small, big], [big, small]]
    )

    utils.face_swap(str(first), str(second), str(tmp_path / "out.jpg"))

    assert predictor.faces == [big, big]


def test_downscale_for_swap_keeps_normal_photos_untouched():
    # At or under the cap the image must pass through unmodified —
    # normal photos are never re-sampled.
    img = np.zeros((200, 300, 3), np.uint8)
    assert utils._downscale_for_swap(img) is img
    img = np.zeros((4000, 400, 3), np.uint8)
    assert utils._downscale_for_swap(img) is img


def test_downscale_for_swap_caps_the_long_edge():
    img = np.zeros((100, 8000, 3), np.uint8)
    assert utils._downscale_for_swap(img).shape == (50, 4000, 3)
    img = np.zeros((6000, 300, 3), np.uint8)
    assert utils._downscale_for_swap(img).shape == (4000, 200, 3)


def test_downscale_for_swap_never_produces_a_zero_dimension():
    # Rounding the short side can hit 0 for a very thin photo (8000x1
    # scales the 1 px side to 0), and cv2.resize raises on a zero
    # dimension — the swap must still run on a 1 px-wide result.
    img = np.zeros((8000, 1, 3), np.uint8)
    assert utils._downscale_for_swap(img).shape == (4000, 1, 3)
    img = np.zeros((1, 8000, 3), np.uint8)
    assert utils._downscale_for_swap(img).shape == (1, 4000, 3)


def test_swap_downscales_oversized_photos(tmp_path, monkeypatch):
    # A phone photo 5000 px wide must not reach the detector at full
    # size: the swap runs on the downscaled copy and the result is at
    # most 4000 px on a side. Landmarks sit in a small disc around
    # (2000, 40) so they still fit the downscaled 4000x80 image.
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    output = tmp_path / "swapped.png"
    img = np.full((100, 5000, 3), (255, 0, 0), np.uint8)
    cv2.circle(img, (2000, 40), 35, (0, 0, 255), -1)
    for x in range(1970, 2031, 10):
        cv2.line(img, (x, 10), (x, 70), (0, 0, 128), 2)
    for y in range(10, 71, 10):
        cv2.line(img, (1970, y), (2030, y), (0, 0, 128), 2)
    assert cv2.imwrite(str(first), img)
    img2 = np.full((100, 5000, 3), (255, 0, 0), np.uint8)
    assert cv2.imwrite(str(second), img2)

    points = []
    # Landmarks are in the *downscaled* image's coordinates: the app
    # detects on the 4000x80 copy, so the face disc drawn at (2000, 40)
    # in the 5000 px original sits at (1600, 32) after the 0.8 scale.
    for n in range(68):
        angle = 2 * math.pi * n / 68
        radius = 16 + 8 * (n % 3)
        points.append(
            (int(1600 + radius * math.cos(angle)), int(32 + radius * math.sin(angle)))
        )
    _fake_models(monkeypatch, points=points)

    utils.face_swap(str(first), str(second), str(output))

    result = cv2.imread(str(output))
    assert result is not None
    assert result.shape == (80, 4000, 3)
    blue, green, red = (int(v) for v in result[32, 1600])
    assert red > 40, (blue, green, red)
    blue, green, red = (int(v) for v in result[5, 5])
    assert blue > 200 and red < 20, (blue, green, red)


def test_swap_rejects_unreadable_images(tmp_path, monkeypatch):
    second = tmp_path / "second.jpg"
    _write_solid_image(second, (255, 0, 0))
    _fake_models(monkeypatch)

    with pytest.raises(ValueError, match="Could not read image"):
        utils.face_swap(str(tmp_path / "missing.jpg"), str(second), str(tmp_path / "out.jpg"))
    with pytest.raises(ValueError, match="Could not read image"):
        utils.face_swap(str(second), str(tmp_path / "missing.jpg"), str(tmp_path / "out.jpg"))


def test_swap_rejects_a_missing_face_in_either_image(tmp_path, monkeypatch):
    first = tmp_path / "first.jpg"
    second = tmp_path / "second.jpg"
    _write_solid_image(first, (0, 0, 255))
    _write_solid_image(second, (255, 0, 0))

    _fake_models(monkeypatch, detector_results=[[], [object()]])
    with pytest.raises(ValueError, match="No face detected in the first image"):
        utils.face_swap(str(first), str(second), str(tmp_path / "out.jpg"))

    _fake_models(monkeypatch, detector_results=[[object()], []])
    with pytest.raises(ValueError, match="No face detected in the second image"):
        utils.face_swap(str(first), str(second), str(tmp_path / "out.jpg"))


def test_swap_rejects_degenerate_landmarks(tmp_path, monkeypatch):
    first = tmp_path / "first.jpg"
    second = tmp_path / "second.jpg"
    _write_solid_image(first, (0, 0, 255))
    _write_solid_image(second, (255, 0, 0))
    _fake_models(monkeypatch, points=[(100, 100)] * 68)

    with pytest.raises(ValueError, match="Could not triangulate"):
        utils.face_swap(str(first), str(second), str(tmp_path / "out.jpg"))


def test_load_models_reports_missing_landmark_file(monkeypatch):
    # The landmark model is not shipped with the repo: on a fresh
    # clone _load_models must say so plainly (with the download link)
    # instead of crashing later inside the detector.
    monkeypatch.setattr(utils, "_detector", None)
    monkeypatch.setattr(utils, "_predictor", None)
    monkeypatch.setattr(os.path, "isfile", lambda path: False)

    with pytest.raises(FileNotFoundError, match="shape_predictor_68_face_landmarks.dat"):
        utils._load_models()


def test_load_models_reports_a_directory_named_like_the_model(tmp_path, monkeypatch):
    # A directory named shape_predictor_68_face_landmarks.dat (an
    # unzip that created a folder instead of the file) passed the old
    # os.path.exists check and then failed inside dlib with a cryptic
    # error quoting the server path. It must report "not found" with
    # the download instructions instead.
    monkeypatch.setattr(utils, "_detector", None)
    monkeypatch.setattr(utils, "_predictor", None)
    monkeypatch.chdir(tmp_path)
    (tmp_path / utils.MODEL_FILENAME).mkdir()

    with pytest.raises(FileNotFoundError, match="shape_predictor_68_face_landmarks.dat"):
        utils._load_models()


def test_load_models_reports_a_corrupt_landmark_file(tmp_path, monkeypatch):
    # A truncated .dat from an interrupted download raises dlib's own
    # RuntimeError quoting the absolute model path, which the app
    # flashed to the visitor. The swap must report plainly that the
    # model could not be loaded (with the re-download fix), leak no
    # server path, and cache neither global, so replacing the file
    # recovers without a restart.
    dlib_stub = sys.modules["dlib"]

    def _corrupt_predictor(path):
        raise RuntimeError(f"Unable to open {path} for reading.")

    monkeypatch.setattr(
        dlib_stub, "get_frontal_face_detector", lambda: object(), raising=False
    )
    monkeypatch.setattr(dlib_stub, "shape_predictor", _corrupt_predictor, raising=False)
    monkeypatch.setattr(utils, "_detector", None)
    monkeypatch.setattr(utils, "_predictor", None)
    monkeypatch.chdir(tmp_path)
    (tmp_path / utils.MODEL_FILENAME).write_bytes(b"truncated")

    with pytest.raises(RuntimeError, match="could not be loaded") as excinfo:
        utils._load_models()

    assert str(tmp_path) not in str(excinfo.value)
    assert utils._detector is None
    assert utils._predictor is None


def test_swap_reports_a_failed_blend(tmp_path, monkeypatch):
    # seamlessClone can fail on a degenerate face hull: the swap must
    # report the blend failure instead of crashing or returning a
    # half-built image.
    first = tmp_path / "first.jpg"
    second = tmp_path / "second.jpg"
    _write_solid_image(first, (0, 0, 255))
    _write_solid_image(second, (255, 0, 0))
    _fake_models(monkeypatch)

    def _failing_clone(*args, **kwargs):
        raise cv2.error("blend failed")

    monkeypatch.setattr(cv2, "seamlessClone", _failing_clone)

    with pytest.raises(RuntimeError, match="Could not blend"):
        utils.face_swap(str(first), str(second), str(tmp_path / "out.jpg"))


def test_warp_face_skips_out_of_bounds_triangles():
    # Landmarks outside the photo (a face half out of frame) must not
    # abort the warp: a triangle outside either image is skipped and
    # the canvas stays black there instead of raising on the crop.
    img = np.zeros((200, 200, 3), np.uint8)
    outside = [(500, 500), (510, 500), (500, 510)]
    inside = [(50, 50), (60, 50), (50, 60)]
    assert not utils._warp_face_onto(img, outside, img, inside, [[0, 1, 2]]).any()
    assert not utils._warp_face_onto(img, inside, img, outside, [[0, 1, 2]]).any()


def test_swap_reports_an_unwritable_output(tmp_path, monkeypatch):
    first = tmp_path / "first.jpg"
    second = tmp_path / "second.jpg"
    _write_solid_image(first, (0, 0, 255))
    _write_solid_image(second, (255, 0, 0))
    _fake_models(monkeypatch)
    # imwrite returns False (it does not raise) when the output cannot
    # be written; the swap must report it instead of claiming success.
    monkeypatch.setattr(cv2, "imwrite", lambda *args, **kwargs: False)

    with pytest.raises(IOError, match="Could not write"):
        utils.face_swap(str(first), str(second), str(tmp_path / "out.jpg"))


def test_load_models_loads_and_caches_predictor(tmp_path, monkeypatch):
    # The success path of _load_models was untested: with the landmark
    # file present (cwd-relative, the backward-compatible lookup) the
    # detector/predictor must load once and be reused on the next call
    # instead of re-reading the large model file per swap.
    dlib_stub = sys.modules["dlib"]
    detector = object()
    predictor = object()
    calls = {"detector": 0, "predictor": 0}

    def _detector():
        calls["detector"] += 1
        return detector

    def _predictor(path):
        calls["predictor"] += 1
        assert path == str(tmp_path / utils.MODEL_FILENAME)
        return predictor

    monkeypatch.setattr(
        dlib_stub, "get_frontal_face_detector", _detector, raising=False
    )
    monkeypatch.setattr(dlib_stub, "shape_predictor", _predictor, raising=False)
    monkeypatch.setattr(utils, "_detector", None)
    monkeypatch.setattr(utils, "_predictor", None)
    monkeypatch.chdir(tmp_path)
    (tmp_path / utils.MODEL_FILENAME).write_bytes(b"fake model")

    assert utils._load_models() == (detector, predictor)
    assert utils._load_models() == (detector, predictor)
    assert calls == {"detector": 1, "predictor": 1}


def test_triangle_indices_return_empty_when_subdiv_fails(monkeypatch):
    # Subdiv2D can raise cv2.error on a degenerate point set: the
    # triangulation must report "no triangles" instead of aborting
    # the swap.
    def _failing_subdiv(rect):
        raise cv2.error("subdiv failed")

    monkeypatch.setattr(cv2, "Subdiv2D", _failing_subdiv)

    assert utils._triangle_indices(_face_points()) == []


def test_triangle_indices_drop_triangles_with_unknown_vertices(monkeypatch):
    # getTriangleList can return a vertex that is not one of the
    # landmarks (a triangle clipped by the subdivision border): that
    # triangle must be dropped, not matched to a wrong landmark or
    # crash the index lookup.
    points = _face_points()
    valid = [
        points[0][0], points[0][1],
        points[1][0], points[1][1],
        points[2][0], points[2][1],
    ]
    stray = [
        9999, 9999,
        points[0][0], points[0][1],
        points[1][0], points[1][1],
    ]

    class _FakeSubdiv:
        def __init__(self, rect):
            pass

        def insert(self, pts):
            pass

        def getTriangleList(self):
            return np.array([valid, stray], dtype=np.float32)

    monkeypatch.setattr(cv2, "Subdiv2D", _FakeSubdiv)

    assert utils._triangle_indices(points) == [[0, 1, 2]]


def test_swap_rejects_a_warp_that_paints_nothing(tmp_path, monkeypatch):
    # If every triangle is skipped (here: every affine transform
    # fails), the warp returns an all-black canvas and the swap used
    # to serve a photo with a blacked-out face as a success. It must
    # fail loudly instead, and write no output file.
    def _failing_affine(src, dst):
        raise cv2.error("affine failed")

    monkeypatch.setattr(cv2, "getAffineTransform", _failing_affine)
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    output = tmp_path / "swapped.png"
    _write_textured_face_image(first)
    _write_solid_image(second, (255, 0, 0))
    _fake_models(monkeypatch)

    with pytest.raises(ValueError, match="Could not warp"):
        utils.face_swap(str(first), str(second), str(output))

    assert not output.exists()


def test_warp_face_skips_triangles_when_affine_transform_fails(monkeypatch):
    # A degenerate source/destination triangle makes
    # getAffineTransform raise cv2.error: that triangle must be
    # skipped and the rest of the warp must continue, not abort.
    def _failing_affine(src, dst):
        raise cv2.error("affine failed")

    monkeypatch.setattr(cv2, "getAffineTransform", _failing_affine)

    img = np.zeros((200, 200, 3), np.uint8)
    points = _face_points()
    triangles = utils._triangle_indices(points)
    assert triangles  # sanity: there is something to warp

    result = utils._warp_face_onto(img, points, img, points, triangles)
    assert not result.any()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
