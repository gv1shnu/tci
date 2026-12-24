import cv2
import numpy as np
import pytest

from packages.vision.video import VideoError, read_frame


def test_time_after_the_last_frame_gives_the_last_frame(tmp_path):
    path = tmp_path / "slow.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 64))
    for i in range(10):
        writer.write(np.full((64, 64, 3), i * 20, np.uint8))
    writer.release()
    # 2 seconds long, but the last frame starts at 1.8 s.
    assert abs(int(read_frame(path, 1.95).mean()) - 180) < 12


def test_unreadable_video_still_fails(tmp_path):
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"not a video")
    with pytest.raises(VideoError):
        read_frame(path, 0)
