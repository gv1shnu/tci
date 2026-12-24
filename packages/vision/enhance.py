import cv2
import numpy as np

# Median brightness (0-255) below which a frame is treated as dark.
DARK_LEVEL = 70


def brighten_if_dark(frame: np.ndarray) -> np.ndarray:
    """Raise local contrast in dark frames before detection; daylight passes through.

    Local contrast (CLAHE) lifts unlit vehicles without washing out headlights,
    which a plain brightness or gamma change does.
    """
    if float(np.median(frame[::8, ::8])) >= DARK_LEVEL:
        return frame
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
