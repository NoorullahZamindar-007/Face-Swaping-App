import cv2
import numpy as np
import dlib
import os
import threading

MODEL_FILENAME = "shape_predictor_68_face_landmarks.dat"

# Phone photos can be 8000+ px on a side: the HOG detector and the
# per-triangle warp crawl on that many pixels, and the pipeline holds
# several full-size copies in memory. Downscale anything over this
# (long edge) before detecting — normal photos pass through untouched
# and the result stays web-sized.
MAX_SWAP_DIMENSION = 4000

_detector = None
_predictor = None
# The Flask dev server is threaded, so two concurrent first requests could
# both see unloaded models and each load the (large) dlib predictor.
_model_lock = threading.Lock()


def _load_models():
    """Load the dlib face detector and landmark predictor on first use.

    Raises a clear error instead of crashing at import time when the
    landmark model file is missing (it is not shipped with the repo).
    """
    global _detector, _predictor
    if _detector is None or _predictor is None:
        with _model_lock:
            if _detector is None or _predictor is None:
                candidates = [
                    os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_FILENAME),
                    os.path.abspath(MODEL_FILENAME),  # backward compatible: old CWD-relative path
                ]
                # isfile, not exists: a directory (or other non-file)
                # named like the model passed the exists check and
                # then failed inside dlib with a cryptic error quoting
                # the server path, which the app flashes to the visitor.
                model_path = next((p for p in candidates if os.path.isfile(p)), None)
                if model_path is None:
                    raise FileNotFoundError(
                        f"Required model file '{MODEL_FILENAME}' not found. Download it from "
                        "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2 "
                        "and place it next to face_swap_utils.py."
                    )
                try:
                    detector = dlib.get_frontal_face_detector()
                    predictor = dlib.shape_predictor(model_path)
                except Exception as exc:
                    # A truncated or corrupt .dat (an interrupted
                    # download) raises dlib's own RuntimeError quoting
                    # the absolute model path; report it plainly
                    # instead, with the fix. Neither global is set, so
                    # replacing the file recovers without a restart.
                    raise RuntimeError(
                        f"Required model file '{MODEL_FILENAME}' could not be loaded; "
                        "it may be corrupt. Download it again from "
                        "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2 "
                        "and place it next to face_swap_utils.py."
                    ) from exc
                _detector = detector
                _predictor = predictor
    return _detector, _predictor


def _landmark_points(predictor, gray, face):
    """The 68 (x, y) landmark points for one detected face."""
    landmarks = predictor(gray, face)
    return [(landmarks.part(n).x, landmarks.part(n).y) for n in range(68)]


def _triangle_indices(points):
    """Delaunay triangulation of *points*, as landmark-index triples.

    Subdiv2D returns triangle vertices as coordinates; each vertex is
    matched back to the landmark it came from, and a triangle is kept
    only when all three of its vertices are landmarks. Returns [] when
    the points cannot be triangulated (degenerate or duplicate points).
    """
    pts = np.array(points, np.int32)
    try:
        rect = cv2.boundingRect(cv2.convexHull(pts))
        subdiv = cv2.Subdiv2D(rect)
        subdiv.insert([tuple(p) for p in points])
        triangles = np.array(subdiv.getTriangleList(), dtype=np.int32)
    except cv2.error:
        return []
    indices = []
    for t in triangles:
        triple = []
        for k in (0, 2, 4):
            matches = np.where((pts == (t[k], t[k + 1])).all(axis=1))[0]
            if len(matches) == 0:
                triple = None
                break
            triple.append(int(matches[0]))
        if triple is not None:
            indices.append(triple)
    return indices


def _warp_face_onto(img1, points1, img2, points2, triangles):
    """Warp img1's face onto img2's face, one triangle at a time.

    The notebook's pipeline (Face_Swap.ipynb): each Delaunay triangle
    of the first face is cropped from img1, affine-warped onto the
    matching triangle of the second face, and painted onto a blank
    canvas the size of img2. Triangles whose affine transform is
    degenerate (collinear landmarks) are skipped instead of aborting
    the whole swap. Returns the canvas: the warped face on black.
    """
    new_face = np.zeros_like(img2)
    height, width = img2.shape[:2]
    for tri in triangles:
        src = np.array([points1[i] for i in tri], np.int32)
        dst = np.array([points2[i] for i in tri], np.int32)
        # Source triangle, cropped from the first image.
        x1, y1, w1, h1 = cv2.boundingRect(src)
        if x1 < 0 or y1 < 0 or x1 + w1 > img1.shape[1] or y1 + h1 > img1.shape[0]:
            continue
        cropped = img1[y1:y1 + h1, x1:x1 + w1]
        src_local = np.array([[p[0] - x1, p[1] - y1] for p in src], np.int32)
        # Destination triangle on the second face.
        x2, y2, w2, h2 = cv2.boundingRect(dst)
        if x2 < 0 or y2 < 0 or x2 + w2 > width or y2 + h2 > height:
            continue
        dst_local = np.array([[p[0] - x2, p[1] - y2] for p in dst], np.int32)
        dst_mask = np.zeros((h2, w2), np.uint8)
        cv2.fillConvexPoly(dst_mask, dst_local, 255)
        try:
            matrix = cv2.getAffineTransform(np.float32(src_local), np.float32(dst_local))
            warped = cv2.warpAffine(cropped, matrix, (w2, h2))
        except cv2.error:
            continue
        warped = cv2.bitwise_and(warped, warped, mask=dst_mask)
        # Reconstructing destination face: only paint where the canvas
        # is still empty, so overlapping triangles do not double up.
        area = new_face[y2:y2 + h2, x2:x2 + w2]
        area_gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
        _, free = cv2.threshold(area_gray, 1, 255, cv2.THRESH_BINARY_INV)
        warped = cv2.bitwise_and(warped, warped, mask=free)
        new_face[y2:y2 + h2, x2:x2 + w2] = cv2.add(area, warped)
    return new_face


def _downscale_for_swap(img):
    """Downscale *img* so its longest side is at most MAX_SWAP_DIMENSION.

    Returns the original image unchanged when it already fits, so
    normal photos are never re-sampled.
    """
    height, width = img.shape[:2]
    longest = max(height, width)
    if longest <= MAX_SWAP_DIMENSION:
        return img
    scale = MAX_SWAP_DIMENSION / longest
    # Rounding can hit 0 for a very thin photo (e.g. 8000x1 px scales
    # the 1 px side to 0), and cv2.resize raises on a zero dimension;
    # clamp each side to at least 1 px so the swap still runs.
    return cv2.resize(
        img,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def _largest_face(faces):
    """The most prominent detected face: the largest by area.

    dlib returns faces in no particular order, so the first face in a
    group photo is not necessarily the biggest one. A face rectangle
    without an area (or any unexpected shape) falls back to the first
    face instead of failing the swap.
    """
    try:
        return max(faces, key=lambda face: face.area())
    except Exception:
        return faces[0]


def _read_image_oriented(path):
    """Read *path* with cv2, honouring the EXIF orientation tag.

    Phone photos taken in portrait carry Orientation 6/8 (rotate 90°)
    in EXIF; cv2.imread ignores the tag, so the image arrived sideways
    and the HOG detector — which expects upright faces — reported "No
    face detected" for a perfectly good portrait photo. Pillow's
    exif_transpose applies the tag; when Pillow is missing or the file
    has no orientation to apply, the cv2 image is returned unchanged,
    so the swap behaves exactly as before. Returns None (like imread)
    when the file cannot be read at all.
    """
    img = cv2.imread(path)
    if img is None:
        return None
    try:
        from PIL import Image, ImageOps
    except ImportError:
        return img
    try:
        with Image.open(path) as pil:
            oriented = ImageOps.exif_transpose(pil)
            if oriented is pil:
                return img
            # np.array copies: asarray would view the temporary
            # converted image's buffer, which is freed on return.
            rgb = np.array(oriented.convert("RGB"))
    except Exception:
        return img
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def face_swap(image1_path, image2_path, output_path):
    """Put the first image's face onto the second image and save it.

    This is the pipeline from Face_Swap.ipynb: Delaunay-triangulate the
    first face's 68 landmarks, affine-warp each triangle onto the
    matching triangle of the second face, then seamless-clone the result
    onto the second photo. The previous implementation never moved any
    pixels between the images — it only masked the first image's face
    region onto a black background and called that a swap, while the
    second image was only checked for having a face.
    """
    detector, predictor = _load_models()

    # Portrait phone photos carry their rotation in EXIF, which
    # cv2.imread ignores: read oriented, or the detector sees a
    # sideways face and reports "No face detected".
    img1 = _read_image_oriented(image1_path)
    img2 = _read_image_oriented(image2_path)
    if img1 is None:
        raise ValueError(f"Could not read image: {image1_path}")
    if img2 is None:
        raise ValueError(f"Could not read image: {image2_path}")

    # Downscale before detecting: a 16 MB upload can still be an
    # 8000+ px phone photo, and the detector/warp would crawl on it.
    img1 = _downscale_for_swap(img1)
    img2 = _downscale_for_swap(img2)

    img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    faces1 = detector(img1_gray)
    if len(faces1) == 0:
        raise ValueError("No face detected in the first image.")
    # The swap needs a face in both images: without this check a
    # faceless second image silently produced a masked first face
    # presented as a "swap" instead of a clear error.
    faces2 = detector(img2_gray)
    if len(faces2) == 0:
        raise ValueError("No face detected in the second image.")

    # The notebook triangulates one face per image: use the largest
    # face found in each, so a group photo swaps the most prominent
    # face instead of whichever the detector happened to list first.
    points1 = _landmark_points(predictor, img1_gray, _largest_face(faces1))
    points2 = _landmark_points(predictor, img2_gray, _largest_face(faces2))
    triangles = _triangle_indices(points1)
    if not triangles:
        raise ValueError("Could not triangulate the detected face.")
    new_face = _warp_face_onto(img1, points1, img2, points2, triangles)
    # Every triangle can be skipped (all out-of-bounds or all degenerate
    # affines): the warp then returns an all-black canvas and the user
    # got a photo with a blacked-out face served as a successful swap.
    # A genuinely all-black face region cannot occur in a real photo
    # (JPEG noise alone prevents it), so fail loudly instead.
    if not new_face.any():
        raise ValueError("Could not warp the detected face onto the second image.")

    # Blend the warped face into the second photo: cut the second
    # face out, add the warped one in, then seamless-clone so the
    # edges match the second photo's lighting.
    hull2 = cv2.convexHull(np.array(points2, np.int32))
    head_mask = np.zeros_like(img2_gray)
    cv2.fillConvexPoly(head_mask, hull2, 255)
    no_face = cv2.bitwise_and(img2, img2, mask=cv2.bitwise_not(head_mask))
    combined = cv2.add(no_face, new_face)
    x, y, w, h = cv2.boundingRect(hull2)
    center = (x + w // 2, y + h // 2)
    try:
        swapped = cv2.seamlessClone(combined, img2, head_mask, center, cv2.NORMAL_CLONE)
    except cv2.error as exc:
        raise RuntimeError("Could not blend the swapped face into the second image.") from exc

    # Write once, after the swap is complete: writing inside the loop
    # rewrote the file once per face (and left a half-masked image on
    # disk if a later face failed), while the final file was always
    # the cumulative mask computed here.
    # The upload/result folders are only created at import, so if
    # static/result/ is deleted while the server runs, imwrite returns
    # False and the user gets a failure flash for a trivially
    # recoverable state. Recreate the output folder here instead.
    parent = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(parent, exist_ok=True)
    # imwrite returns False (it does not raise) when the disk is full
    # or the path is unwritable, so verify it before claiming success.
    if not cv2.imwrite(output_path, swapped):
        raise IOError(f"Could not write the swapped image to: {output_path}")
