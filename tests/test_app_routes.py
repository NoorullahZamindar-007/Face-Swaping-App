"""Route tests for the Face Swap app's upload flow.

The helpers tests stub Flask entirely, so the POST route and the 413
handler had zero coverage: the per-image upload limit, the magic-byte
check and the flash messages were only ever exercised by hand. These
tests use the real Flask test client with face_swap stubbed out.

dlib is not installed in the test environment and face_swap_utils
imports it at module level, so both are stubbed before importing the
app — the stubs only stand in for the swap itself, never for the
upload/validation code under test.
"""

import io
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# test_app_helpers.py installs minimal flask/werkzeug stubs in
# sys.modules when it runs first in the suite, and imports the app
# against them; the route tests need the real packages, so drop the
# stubs and any app module imported against them (a stub module has
# no __file__).
_dropped_stub = False
for _name in ("flask", "werkzeug", "werkzeug.utils", "face_swap_utils"):
    _mod = sys.modules.get(_name)
    if _mod is not None and getattr(_mod, "__file__", None) is None:
        del sys.modules[_name]
        _dropped_stub = True
if _dropped_stub:
    for _name in ("face_swap_app.app", "face_swap_app"):
        sys.modules.pop(_name, None)

if "dlib" not in sys.modules:
    sys.modules["dlib"] = types.ModuleType("dlib")

if "face_swap_utils" not in sys.modules:
    utils_stub = types.ModuleType("face_swap_utils")
    utils_stub.face_swap = lambda *a, **k: None
    sys.modules["face_swap_utils"] = utils_stub

import face_swap_app.app as app_module  # noqa: E402
# Imported after the stub-drop above: test_app_helpers.py may have
# installed a werkzeug stub in sys.modules, and importing this at the
# top of the file would resolve against the stub instead of the real
# package.
import werkzeug.datastructures  # noqa: E402

# The root shim (imported by the helpers tests against the stub Flask)
# still points at the stub-bound app object; rebind it to the real app
# so test_app_copies_stay_in_sync keeps passing in a shared session.
_root_app = sys.modules.get("app")
if _root_app is not None:
    for _name, _value in vars(app_module).items():
        if not _name.startswith("__"):
            setattr(_root_app, _name, _value)

app = app_module.app


def _jpeg(size, seed=b"A"):
    """Valid-JPEG-magic bytes of exactly *size* bytes."""
    header = b"\xff\xd8\xff\xe0" + b"\x00\x10JFIF\x00"
    body = (seed * ((size // len(seed)) + 1))[: max(0, size - len(header))]
    return header + body


def _png(size):
    header = b"\x89PNG\r\n\x1a\n" + b"\x00" * 4
    return header + b"B" * max(0, size - len(header))


@pytest.fixture
def client(monkeypatch, tmp_path):
    """Test client writing uploads/results into tmp dirs, not the repo."""
    upload_dir = tmp_path / "uploads"
    result_dir = tmp_path / "result"
    upload_dir.mkdir()
    result_dir.mkdir()
    monkeypatch.setitem(app.config, "UPLOAD_FOLDER", str(upload_dir))
    monkeypatch.setitem(app.config, "RESULT_FOLDER", str(result_dir))
    app.config["TESTING"] = True
    return app.test_client()


@pytest.fixture
def stub_swap(monkeypatch, tmp_path):
    """Replace face_swap with a stub that writes a dummy result file."""

    def fake_swap(path1, path2, result_path):
        Path(result_path).write_bytes(b"fake result")

    monkeypatch.setattr(app_module, "face_swap", fake_swap)


def _files(first, second):
    return {
        "image1": (io.BytesIO(first[1]), first[0]),
        "image2": (io.BytesIO(second[1]), second[0]),
    }


def test_get_index_shows_upload_limit(client):
    response = client.get("/")

    assert response.status_code == 200
    assert b"under 16 MB" in response.data


def test_missing_page_renders_error_page(client):
    # Any unknown URL used to show Flask's bare 404 page instead of
    # the app's own error page with a way back to the upload form.
    response = client.get("/no-such-page")

    assert response.status_code == 404
    assert b"404" in response.data
    assert b"Page not found" in response.data
    assert b"Back to the face swap form" in response.data


def test_post_missing_first_file_flashes(client):
    response = client.post(
        "/",
        data={"image2": (io.BytesIO(_jpeg(100)), "two.jpg")},
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"Please choose the first image." in response.data


def test_post_missing_second_file_flashes(client):
    response = client.post(
        "/",
        data={"image1": (io.BytesIO(_jpeg(100)), "one.jpg")},
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"Please choose the second image." in response.data


def test_post_bad_extension_rejected(client):
    response = client.post(
        "/",
        data=_files(("one.txt", b"hello"), ("two.jpg", _jpeg(100))),
        follow_redirects=True,
    )

    assert b"Both uploads must be images" in response.data


def test_post_identical_files_rejected(client):
    data = _jpeg(100)
    response = client.post(
        "/",
        data=_files(("one.jpg", data), ("two.jpg", data)),
        follow_redirects=True,
    )

    assert b"Please upload two different images." in response.data


def test_post_renamed_text_file_rejected(client):
    response = client.post(
        "/",
        data=_files(("one.jpg", b"this is not an image"), ("two.jpg", _jpeg(100))),
        follow_redirects=True,
    )

    assert b"not a valid image" in response.data


def test_post_empty_files_report_invalid_image_not_same_upload(client):
    response = client.post(
        "/",
        data=_files(("one.jpg", b""), ("two.jpg", b"")),
        follow_redirects=True,
    )

    # Two empty files used to trip the same_upload check first and
    # wrongly report "two different images".
    assert b"not a valid image" in response.data
    assert b"two different images" not in response.data


def test_post_oversized_single_image_rejected(client, monkeypatch):
    monkeypatch.setattr(app_module, "_max_upload_mb", 1)

    response = client.post(
        "/",
        data=_files(("one.jpg", _jpeg(1024 * 1024 + 1)), ("two.jpg", _jpeg(100))),
        follow_redirects=True,
    )

    assert b"Each image must be under 1 MB." in response.data


def test_post_two_legal_images_combined_over_old_cap_succeeds(
    client, monkeypatch, stub_swap
):
    # The old MAX_CONTENT_LENGTH capped the whole request at one image's
    # limit, so two legal 0.6 MB images (1.2 MB combined) were rejected.
    monkeypatch.setattr(app_module, "_max_upload_mb", 1)
    monkeypatch.setitem(
        app.config, "MAX_CONTENT_LENGTH", (2 * 1024 * 1024) + 65536
    )

    response = client.post(
        "/",
        data=_files(
            ("one.jpg", _jpeg(600_000, seed=b"A")),
            ("two.jpg", _jpeg(600_000, seed=b"B")),
        ),
    )

    assert response.status_code == 200
    assert b"<h2>Result</h2>" in response.data


def test_post_save_failure_flashes_and_removes_partial_upload(
    client, monkeypatch
):
    # A failed save (disk full, unwritable folder) must report cleanly
    # instead of a bare 500 — and the first file, already saved, must
    # not be left behind as a partial upload.
    original_save = werkzeug.datastructures.FileStorage.save
    calls = {"n": 0}

    def flaky_save(self, dst, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk full")
        return original_save(self, dst, *args, **kwargs)

    monkeypatch.setattr(
        werkzeug.datastructures.FileStorage, "save", flaky_save
    )

    response = client.post(
        "/",
        data=_files(("one.jpg", _jpeg(100, seed=b"A")), ("two.jpg", _jpeg(100, seed=b"B"))),
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"Could not save the uploaded images" in response.data
    assert os.listdir(app.config["UPLOAD_FOLDER"]) == []
    assert os.listdir(app.config["RESULT_FOLDER"]) == []


def test_post_failed_swap_flashes_error_and_leaves_no_orphans(
    client, monkeypatch
):
    # A failed swap (no face in one photo, a bad landmark file) must
    # report the error instead of a bare 500 — and must not leave the
    # uploaded face photos (or a half-written result) sitting in the
    # publicly served static folders for the prune to find later.
    def failing_swap(path1, path2, result_path):
        raise ValueError("No face detected in the first image.")

    monkeypatch.setattr(app_module, "face_swap", failing_swap)

    response = client.post(
        "/",
        data=_files(("one.jpg", _jpeg(100, seed=b"A")), ("two.jpg", _jpeg(100, seed=b"B"))),
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"Face swap failed" in response.data
    assert b"No face detected in the first image." in response.data
    assert os.listdir(app.config["UPLOAD_FOLDER"]) == []
    assert os.listdir(app.config["RESULT_FOLDER"]) == []


def test_post_successful_swap_removes_uploaded_photos(
    client, monkeypatch, stub_swap
):
    # The swap output is already written when the route returns, so
    # the source face photos must not stay in the publicly served
    # static folder: only the result file may remain.
    response = client.post(
        "/",
        data=_files(("one.jpg", _jpeg(100, seed=b"A")), ("two.jpg", _jpeg(100, seed=b"B"))),
    )

    assert response.status_code == 200
    assert b"<h2>Result</h2>" in response.data
    assert os.listdir(app.config["UPLOAD_FOLDER"]) == []
    assert len(os.listdir(app.config["RESULT_FOLDER"])) == 1


def test_post_health_returns_branded_405_page(client):
    # /health only accepts GET: a POST used to show Flask's bare 405
    # page instead of the app's own error page with a way back to the form.
    response = client.post("/health")

    assert response.status_code == 405
    assert b"405" in response.data
    assert b"Method not allowed" in response.data
    assert b"Back to the face swap form" in response.data


def test_health_returns_ok(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_responses_carry_security_headers(client):
    # The app publicly serves user-uploaded images from /static:
    # nosniff stops a crafted upload being MIME-sniffed as HTML/JS,
    # DENY stops the upload form being framed for clickjacking, and
    # the CSP keeps any injected script from running (the pages use
    # inline styles only, no inline scripts or external resources).
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Content-Security-Policy"] == (
        "default-src 'self'; img-src 'self'; style-src 'unsafe-inline'"
    )


def test_error_page_carries_security_headers(client):
    # after_request must run on error pages too, not just the form.
    response = client.get("/no-such-page")

    assert response.status_code == 404
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Content-Security-Policy"] == (
        "default-src 'self'; img-src 'self'; style-src 'unsafe-inline'"
    )


def test_server_error_renders_error_page(client, monkeypatch):
    # An unhandled exception used to show Flask's bare 500 page
    # instead of the app's own error page with a way back to the form.
    # TESTING must be False for Flask to invoke the 500 handler
    # instead of propagating the exception to the test.
    def _boom():
        raise RuntimeError("boom")

    monkeypatch.setitem(app.view_functions, "index", _boom)
    monkeypatch.setitem(app.config, "TESTING", False)

    response = client.get("/")

    assert response.status_code == 500
    assert b"500" in response.data
    assert b"Something went wrong" in response.data
    assert b"Back to the face swap form" in response.data


def test_post_over_request_limit_shows_413_message(client, monkeypatch):
    monkeypatch.setattr(app_module, "_max_upload_mb", 1)
    monkeypatch.setitem(app.config, "MAX_CONTENT_LENGTH", 100)

    response = client.post(
        "/",
        data=_files(("one.jpg", _jpeg(100)), ("two.jpg", _jpeg(100))),
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"Image too large - please keep each upload under 1 MB." in response.data


@pytest.mark.parametrize("bad_value", ["0", "-3", "abc"])
def test_max_upload_mb_falls_back_to_16_when_misconfigured(tmp_path, bad_value):
    # MAX_UPLOAD_MB of 0, a negative number or a non-number is invalid
    # config, not "reject every upload": the module-level fallback must
    # restore the 16 MB default. Exercised in a subprocess because the
    # fallback only runs at import time; UPLOAD_RETENTION_SECONDS=-1
    # keeps the import-time prune from touching the repo's real
    # folders, and a stub dlib stands in for the uninstalled package.
    repo_root = Path(__file__).resolve().parents[1]
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir()
    (stub_dir / "dlib.py").write_text("")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(repo_root), str(stub_dir)])
    env["MAX_UPLOAD_MB"] = bad_value
    env["UPLOAD_RETENTION_SECONDS"] = "-1"
    code = (
        "import face_swap_app.app as m; "
        "print(m._max_upload_mb); print(m.app.config['MAX_CONTENT_LENGTH'])"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["16", str(2 * 16 * 1024 * 1024 + 65536)]


def test_template_folder_falls_back_to_nested_copy(tmp_path):
    # The app points Flask at the templates next to app.py, falling
    # back to a nested face_swap_app/templates copy when they are
    # missing. Copy the package without its templates and check the
    # fallback folder is the one Flask gets.
    layout = tmp_path / "layout"
    pkg = layout / "face_swap_app"
    (pkg / "face_swap_app" / "templates").mkdir(parents=True)
    shutil.copy(
        Path(__file__).resolve().parents[1] / "face_swap_app" / "app.py",
        pkg / "app.py",
    )
    (layout / "face_swap_utils.py").write_text(
        "def face_swap(*args, **kwargs):\n    return None\n"
    )
    assert not (pkg / "templates").exists()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(layout)
    env["UPLOAD_RETENTION_SECONDS"] = "-1"
    code = "import face_swap_app.app as m; print(m.app.template_folder)"

    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=str(layout),
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(pkg / "face_swap_app" / "templates")


def test_post_invalid_filename_after_sanitising_flashes(client, monkeypatch):
    # unique_filename() always prefixes a random id, so the empty-name
    # check must run on the sanitised base name first: a filename
    # werkzeug strips to nothing must flash "Invalid file name"
    # instead of saving a file called "<id>_".
    def _stripping_secure_filename(name):
        return "" if name == "first.jpg" else name

    monkeypatch.setattr(app_module, "secure_filename", _stripping_secure_filename)

    response = client.post(
        "/",
        data=_files(
            ("first.jpg", _jpeg(100, seed=b"A")),
            ("second.jpg", _jpeg(100, seed=b"B")),
        ),
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"Invalid file name" in response.data
    assert os.listdir(app.config["UPLOAD_FOLDER"]) == []


def test_post_successful_swap_survives_cleanup_failure(
    client, monkeypatch, stub_swap
):
    # After a successful swap the route deletes the two source photos;
    # if a delete fails (a file vanished between save and cleanup) the
    # OSError must be swallowed and the result page still rendered,
    # not a 500 after the swap already succeeded.
    def _failing_remove(path, *args, **kwargs):
        raise OSError("gone")

    monkeypatch.setattr(os, "remove", _failing_remove)

    response = client.post(
        "/",
        data=_files(
            ("one.jpg", _jpeg(100, seed=b"A")),
            ("two.jpg", _jpeg(100, seed=b"B")),
        ),
    )

    assert response.status_code == 200
    assert b"<h2>Result</h2>" in response.data


def test_main_block_starts_server_with_validated_env(monkeypatch):
    # The `if __name__ == "__main__"` block was the only untested code
    # left in face_swap_app/app.py: an out-of-range PORT must fall back
    # to 5000 and FLASK_DEBUG must reach app.run, so a typo in the
    # deploy config cannot crash startup or leak the debugger.
    import flask
    import runpy

    captured = {}

    def fake_run(self, *args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(flask.Flask, "run", fake_run)
    monkeypatch.setenv("PORT", "70000")
    monkeypatch.setenv("FLASK_HOST", "0.0.0.0")
    monkeypatch.setenv("FLASK_DEBUG", "1")

    runpy.run_path(
        str(
            Path(__file__).resolve().parents[1] / "face_swap_app" / "app.py"
        ),
        run_name="__main__",
    )

    assert captured == {"host": "0.0.0.0", "port": 5000, "debug": True}


def test_root_shim_main_block_starts_server_with_validated_env(monkeypatch):
    # `python app.py` from the repo root is the documented launch
    # command, but its `__main__` block was the only untested code
    # left in the root shim: an out-of-range PORT must fall back to
    # 5000 and FLASK_DEBUG must reach app.run, so a typo in the
    # deploy config cannot crash startup or leak the debugger.
    import flask
    import runpy

    captured = {}

    def fake_run(self, *args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(flask.Flask, "run", fake_run)
    monkeypatch.setenv("PORT", "70000")
    monkeypatch.setenv("FLASK_HOST", "0.0.0.0")
    monkeypatch.setenv("FLASK_DEBUG", "1")

    runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "app.py"),
        run_name="__main__",
    )

    assert captured == {"host": "0.0.0.0", "port": 5000, "debug": True}


def test_direct_helper_run_reports_skipped_fixture_tests():
    # Running tests/test_app_helpers.py directly used to print "all
    # face-swap helper tests pass" while silently skipping the
    # fixture-based tests — a false green signal for the tests that
    # never ran. The direct runner must report how many it skipped
    # (6 fixture-based tests at the time of writing).
    repo_root = Path(__file__).resolve().parents[1]

    result = subprocess.run(
        [sys.executable, str(repo_root / "tests" / "test_app_helpers.py")],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert "6 skipped" in result.stdout
