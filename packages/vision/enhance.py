import cv2
import numpy as np

# Median brightness (0-255) below which a frame is treated as dark, and as night.
DARK_LEVEL = 70
NIGHT_LEVEL = 30


def brighten_if_dark(frame: np.ndarray) -> np.ndarray:
    """Make vehicles in dark frames easier to detect; daylight passes through."""
    level = float(np.median(frame[::8, ::8]))
    if level >= DARK_LEVEL:
        return frame
    if level < NIGHT_LEVEL:
        return _even_out(frame)
    # Dusk: local contrast (CLAHE) lifts unlit vehicles without washing out headlights,
    # which a plain brightness or gamma change does.
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _even_out(frame: np.ndarray) -> np.ndarray:
    """Divide every pixel by the brightness around it.

    At night a headlight's glow hides the vehicle that carries it, and vehicles without
    lights are nearly black. Relative brightness brings out the shape of both. The light
    blur first keeps sensor noise from being amplified along with them.
    """
    height, width = frame.shape[:2]
    smooth = cv2.GaussianBlur(frame, (0, 0), 1.0).astype(np.float32)
    small = cv2.resize(
        smooth.max(axis=2), (max(1, width // 4), max(1, height // 4)), interpolation=cv2.INTER_AREA
    )
    around = cv2.resize(cv2.GaussianBlur(small, (0, 0), max(1.0, width / 530)), (width, height))
    return np.clip(smooth / (around[..., None] + 6) * 90, 0, 255).astype(np.uint8)
