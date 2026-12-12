from flask import Flask, jsonify, render_template, request, redirect, url_for, flash
import os
import time
import uuid
from face_swap_utils import face_swap
from werkzeug.utils import secure_filename

# Absolute folders next to this file, created on startup, so uploads never
# fail with FileNotFoundError on a fresh clone (old code used CWD-relative
# paths that were never created).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# The repo keeps two copies of this app (root and face_swap_app/) but the
# templates live only under face_swap_app/: the root copy used Flask's
# default template folder, so every GET / raised TemplateNotFound. Point
# Flask at the templates next to this file when they exist, else at the
# face_swap_app/ copy, so both copies serve pages.
_TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")
if not os.path.isdir(_TEMPLATE_DIR):
    _TEMPLATE_DIR = os.path.join(BASE_DIR, "face_swap_app", "templates")
app = Flask(__name__, template_folder=_TEMPLATE_DIR)
# Session-signing key comes from the environment; the fallback is only for
# local development. Set SECRET_KEY in production - the default key lets
# anyone forge session cookies.
app.secret_key = os.environ.get("SECRET_KEY", "change-this-secret-key")

UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
RESULT_FOLDER = os.path.join(BASE_DIR, 'static', 'result')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Uploaded face photos are sensitive and pile up forever on a
# long-running server. Delete files older than a day on startup so the
# app does not hoard user photos (or fill the disk). The window is
# configurable via UPLOAD_RETENTION_SECONDS; the current result image is
# always fresh, so it is never touched by the prune.
def _env_int(name, default):
    """Read an integer environment variable, falling back to *default* when
    unset or malformed instead of crashing the app at startup."""
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _valid_port(port, default=5000):
    """Return a usable TCP port, falling back to *default* when the
    configured value is out of range.

    A PORT of 0 asks the OS for a random port the user cannot find, and
    a negative or >65535 value crashes app.run at startup; a typo like
    70000 used to kill the app instead of starting on the default port.
    """
    try:
        port = int(port)
    except (TypeError, ValueError):
        return default
    if 1 <= port <= 65535:
        return port
    return default


# Reject oversized uploads before they are read into memory (16 MB default
# cap). Read through _env_int (not a bare int() cast) so a malformed
# MAX_UPLOAD_MB value falls back to 16 instead of crashing startup. A
# zero or negative value is likewise invalid config, not "reject every
# upload" (or disable the cap): fall back to 16 there too.
# MAX_CONTENT_LENGTH caps the whole multipart request, not one file, so
# it must allow two per-image limits plus multipart overhead: capping it
# at one limit rejected two legal images whose combined size exceeded it.
# The per-file check in index() enforces the promised per-image limit.
_max_upload_mb = _env_int("MAX_UPLOAD_MB", 16)
if _max_upload_mb <= 0:
    _max_upload_mb = 16
app.config["MAX_CONTENT_LENGTH"] = (2 * _max_upload_mb * 1024 * 1024) + 65536


STALE_FILE_MAX_AGE_SECONDS = _env_int("UPLOAD_RETENTION_SECONDS", 24 * 3600)


def _prune_stale_files(folder, max_age_seconds):
    """Delete files in *folder* older than *max_age_seconds*; return the count."""
    # A zero or negative retention window is invalid config, not
    # "delete everything": now - mtime is greater than a zero (or
    # negative) age for every file that exists, so without this guard
    # UPLOAD_RETENTION_SECONDS=0 wiped the folders on every request —
    # including a concurrent request's just-saved upload, deleted
    # mid-swap, and the result image before it could be downloaded.
    if max_age_seconds is None or max_age_seconds <= 0:
        return 0
    removed = 0
    now = time.time()
    try:
        names = os.listdir(folder)
    except OSError:
        return 0
    for name in names:
        path = os.path.join(folder, name)
        try:
            if os.path.isfile(path) and now - os.path.getmtime(path) > max_age_seconds:
                os.remove(path)
                removed += 1
        except OSError:
            continue
    return removed


_prune_stale_files(UPLOAD_FOLDER, STALE_FILE_MAX_AGE_SECONDS)
_prune_stale_files(RESULT_FOLDER, STALE_FILE_MAX_AGE_SECONDS)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'webp'}


def _user_facing_error(exc, *paths):
    """Strip server filesystem paths out of an error message before it is
    flashed to the browser.

    face_swap errors quote the absolute upload/result paths ("Could not
    read image: /srv/.../static/uploads/xxxx_photo.jpg"), and flashing
    them verbatim would leak the server directory layout to any visitor
    (the template previously had the same leak via absolute result
    paths). Replace each known path with its basename; anything else in
    the message is already user-safe text.
    """
    message = str(exc)
    for path in paths:
        if path:
            message = message.replace(path, os.path.basename(path))
    return message


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _file_exceeds_limit(file, max_bytes):
    """True when an uploaded file is over max_bytes.

    The stream is rewound afterwards so the later .save() still writes
    the full file. Returns False when the size cannot be determined, so
    a read failure never blocks a legitimate upload.
    """
    try:
        file.seek(0, os.SEEK_END)
        size = file.tell()
        file.seek(0)
    except Exception:
        return False
    return size > max_bytes


# Magic signatures for the extensions allowed_file() accepts, so a text
# file renamed to photo.jpg is caught here instead of failing late in
# face_swap with a misleading "Could not read image". WebP needs the
# "WEBP" marker at offset 8; the others are plain prefixes.
_IMAGE_MAGIC = (
    b"\xff\xd8\xff",  # JPEG
    b"\x89PNG\r\n\x1a\n",  # PNG
    b"BM",  # BMP
)


def _is_valid_image_stream(file):
    """True when the stream starts with a known image magic signature.

    An empty upload has no signature and is rejected, so two empty files
    no longer trip the same_upload check first and wrongly report
    "Please upload two different images". The stream is rewound
    afterwards so the later .save() still writes the full file.
    Returns False when the stream cannot be read, so a read failure
    never blocks a legitimate upload.
    """
    try:
        file.seek(0)
        header = file.read(12)
        file.seek(0)
    except Exception:
        return False
    if not header:
        return False
    if header.startswith(_IMAGE_MAGIC):
        return True
    return header.startswith(b"RIFF") and header[8:12] == b"WEBP"


def unique_filename(filename):
    """Prefix the sanitized name with a short random id.

    Two users uploading "photo.jpg" at the same time must not overwrite
    each other's in-progress files, and the stale-file prune must not
    delete a file another request is still writing.
    """
    return f"{uuid.uuid4().hex[:8]}_{filename}"


def same_upload(file1, file2):
    """True when two uploaded files hold identical bytes.

    Swapping a face with itself is not a swap: uploading the same photo
    twice used to run the detector and render a masked copy of the first
    image as a "result". Both streams are rewound afterwards so the
    later .save() calls still write the full files. Reads are chunked
    (64 KB) so two 16 MB uploads never sit whole in memory at once —
    the old version read both fully (~32 MB per request) before
    comparing. Reads are bounded by MAX_CONTENT_LENGTH. Returns False
    when either stream cannot be read or rewound, so a read failure
    never blocks a legitimate upload.
    """
    try:
        while True:
            chunk1 = file1.read(65536)
            chunk2 = file2.read(65536)
            if chunk1 != chunk2:
                return False
            if not chunk1:
                return True
    except Exception:
        return False
    finally:
        for f in (file1, file2):
            try:
                f.seek(0)
            except Exception:
                pass


@app.errorhandler(413)
def upload_too_large(_error):
    """Oversized upload: explain the limit instead of a bare 413 page."""
    flash(f"Image too large - please keep each upload under {_max_upload_mb} MB.")
    return redirect(url_for("index"))


@app.errorhandler(404)
def page_not_found(_error):
    """Unknown URL: show the app's own error page, not Flask's bare 404."""
    return render_template(
        "error.html",
        code=404,
        title="Page not found",
        message="That page does not exist on this app.",
    ), 404


@app.errorhandler(405)
def method_not_allowed(_error):
    """Wrong-method request (e.g. POST to the GET-only /health probe):
    show the app's own error page, not Flask's bare 405."""
    return render_template(
        "error.html",
        code=405,
        title="Method not allowed",
        message="This page does not accept that request — use the face swap form instead.",
    ), 405


@app.errorhandler(500)
def server_error(_error):
    """Unhandled exception: show the app's own error page, not Flask's bare 500."""
    return render_template(
        "error.html",
        code=500,
        title="Something went wrong",
        message="An unexpected error occurred. Please try again.",
    ), 500


@app.after_request
def _add_security_headers(response):
    """Hardening headers on every response, including error pages.

    The app publicly serves user-uploaded images from /static: nosniff
    stops a crafted upload being MIME-sniffed as HTML/JS, DENY stops
    the upload form being framed for clickjacking, and the CSP keeps
    any injected script from running — the pages use inline styles
    only, no inline scripts and no external resources, so
    'unsafe-inline' is needed for style-src alone.
    """
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self'; style-src 'unsafe-inline'"
    )
    return response


@app.route("/health", methods=["GET"])
def health():
    """Liveness probe for PaaS/container hosts: always 200 while the
    app is up."""
    return jsonify({"status": "ok"}), 200


@app.route('/', methods=['GET', 'POST'])
def index():
    # The startup-only prune never re-runs on a long-running
    # server, so re-prune per request: only files older than
    # the retention window are removed, so in-progress uploads
    # and fresh results are never touched.
    _prune_stale_files(UPLOAD_FOLDER, STALE_FILE_MAX_AGE_SECONDS)
    _prune_stale_files(RESULT_FOLDER, STALE_FILE_MAX_AGE_SECONDS)
    if request.method == 'POST':
        # .get() instead of [] so a malformed form cannot raise KeyError
        file1 = request.files.get('image1')
        file2 = request.files.get('image2')

        if not file1 or not file1.filename:
            flash('Please choose the first image.')
            return redirect(url_for('index'))
        if not file2 or not file2.filename:
            flash('Please choose the second image.')
            return redirect(url_for('index'))
        if not allowed_file(file1.filename) or not allowed_file(file2.filename):
            flash('Both uploads must be images (png, jpg, jpeg, bmp, webp).')
            return redirect(url_for('index'))
        # MAX_CONTENT_LENGTH caps the whole request, so enforce the
        # promised per-image limit here, before anything is saved.
        max_bytes = _max_upload_mb * 1024 * 1024
        if _file_exceeds_limit(file1, max_bytes) or _file_exceeds_limit(file2, max_bytes):
            flash(f'Each image must be under {_max_upload_mb} MB.')
            return redirect(url_for('index'))
        # Extension-only validation let a renamed text file through to
        # face_swap; check the magic bytes before the same_upload check,
        # so empty files report "not a valid image" instead of
        # "two different images".
        if not _is_valid_image_stream(file1) or not _is_valid_image_stream(file2):
            flash('That file is not a valid image - please upload a real png/jpg/jpeg/bmp/webp photo.')
            return redirect(url_for('index'))
        if same_upload(file1, file2):
            flash('Please upload two different images.')
            return redirect(url_for('index'))

        # Unique names so concurrent uploads with the same original
        # filename (e.g. two users uploading "photo.jpg") do not
        # overwrite each other.
        # unique_filename() always prefixes a random id, so the sanitized
        # base name must be validated first - otherwise this check could
        # never trigger (e.g. for names werkzeug strips to nothing).
        base1 = secure_filename(file1.filename)
        base2 = secure_filename(file2.filename)
        if not base1 or not base2:
            flash('Invalid file name, please rename the images and try again.')
            return redirect(url_for('index'))
        filename1 = unique_filename(base1)
        filename2 = unique_filename(base2)

        path1 = os.path.join(app.config['UPLOAD_FOLDER'], filename1)
        path2 = os.path.join(app.config['UPLOAD_FOLDER'], filename2)
        # A failed save (disk full, unwritable folder) used to raise
        # an unhandled 500 and could leave a half-written upload
        # behind; report it cleanly and remove any partial file.
        try:
            file1.save(path1)
            file2.save(path2)
        except OSError:
            for partial in (path1, path2):
                try:
                    os.remove(partial)
                except OSError:
                    pass
            flash('Could not save the uploaded images. Please try again.')
            return redirect(url_for('index'))

        result_path = os.path.join(app.config['RESULT_FOLDER'], unique_filename('swapped.jpg'))
        try:
            face_swap(path1, path2, result_path)
        except Exception as exc:
            # A failed swap must not leave orphan uploads behind for the
            # startup prune to clean up hours later.
            for stale in (path1, path2, result_path):
                try:
                    os.remove(stale)
                except OSError:
                    pass
            flash(f'Face swap failed: {_user_facing_error(exc, path1, path2, result_path)}')
            return redirect(url_for('index'))

        # Pass a static-relative path; the template used to split the
        # absolute filesystem path on 'static/', which breaks on Windows
        # (backslashes) and leaks the server directory layout.
        # The swap output is already written: the source face photos
        # are no longer needed and must not sit in the publicly
        # served static folder until the next startup prune.
        for uploaded in (path1, path2):
            try:
                os.remove(uploaded)
            except OSError:
                pass

        result_image = 'result/' + os.path.basename(result_path)
        return render_template(
            'index.html', result_image=result_image, max_upload_mb=_max_upload_mb
        )

    return render_template(
        'index.html', result_image=None, max_upload_mb=_max_upload_mb
    )


if __name__ == "__main__":
    # Debug mode only when explicitly enabled; never in production.
    # Host/port are overridable so container and PaaS hosts that assign $PORT
    # can start the app. A malformed PORT (e.g. "abc") falls back to 5000
    # instead of crashing startup, and out-of-range values (0, negative,
    # >65535) do the same: 0 would bind a random port the user cannot find.
    app.run(
        host=os.environ.get("FLASK_HOST", "127.0.0.1"),
        port=_valid_port(_env_int("PORT", 5000)),
        debug=os.environ.get("FLASK_DEBUG", "0") == "1",
    )
