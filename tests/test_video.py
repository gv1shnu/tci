import pytest

from fixtures.synthetic import make_video
from packages.shared.config import Settings, settings
from packages.shared.storage import storage
from packages.vision.video import VideoError, check_length, normalize, probe, validate_header


def test_real_video_probe_and_normalization(tmp_path):
    source = tmp_path / "fixture.mp4"
    target = tmp_path / "normalized.mp4"
    make_video(source)
    validate_header(source, "fixture.mp4", "video/mp4")
    metadata = probe(source)
    assert metadata["width"] == 720
    assert metadata["duration_seconds"] == 3
    normalize(source, target)
    assert probe(target)["codec"] == "h264"


def test_corruption_and_unsupported_type(tmp_path):
    source = tmp_path / "bad.mp4"
    source.write_bytes(b"not video")
    with pytest.raises(VideoError):
        validate_header(source, "bad.mp4", "video/mp4")
    with pytest.raises(VideoError):
        validate_header(source, "bad.exe", "video/mp4")
    with pytest.raises(VideoError):
        probe(source)


def test_path_traversal():
    with pytest.raises(ValueError):
        storage.resolve("../../etc/passwd")
    with pytest.raises(ValueError):
        storage.remove_tree(".")


def test_minimum_clip_length_defaults_to_six_minutes(monkeypatch):
    monkeypatch.delenv("MIN_DURATION_SECONDS")
    assert Settings(_env_file=None).min_duration_seconds == 360


def test_short_clip_is_rejected_with_the_reason(client, tmp_path, monkeypatch):
    monkeypatch.setattr(settings(), "min_duration_seconds", 360)
    source = tmp_path / "short.mp4"
    make_video(source)
    with source.open("rb") as f:
        response = client.post("/api/v1/videos", files={"file": ("short.mp4", f, "video/mp4")})
    assert response.status_code == 422
    message = response.json()["error"]["message"]
    assert "at least 6 minutes" in message and "temporary pause" in message


def test_length_check_allows_rounding_at_the_limit(monkeypatch):
    monkeypatch.setattr(settings(), "min_duration_seconds", 360)
    check_length(359.9)
    with pytest.raises(VideoError):
        check_length(350)
