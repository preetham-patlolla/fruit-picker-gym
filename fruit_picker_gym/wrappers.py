"""Observation wrappers for image-based training."""

import cv2
import gymnasium
import numpy as np


def to_grayscale_resized(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Convert an RGB uint8 frame of any resolution to uint8 grayscale of shape (height, width, 1)."""
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Expected an RGB frame of shape (H, W, 3), got {frame.shape}")
    gray = cv2.cvtColor(np.ascontiguousarray(frame, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    height, width = size
    resized = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
    return resized[:, :, np.newaxis]


class GrayscaleResizeObservation(gymnasium.ObservationWrapper):
    """Replace the state observation with a grayscale camera image in [0, 255].

    The wrapped environment must expose capture_rgb() returning an RGB uint8 frame.
    Keeping uint8 lets SB3 CnnPolicy scale pixels itself (normalize_images=True).
    """

    def __init__(self, env: gymnasium.Env, size: tuple[int, int] = (84, 84)):
        super().__init__(env)
        self.size = size
        self.observation_space = gymnasium.spaces.Box(0, 255, shape=(*size, 1), dtype=np.uint8)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        return to_grayscale_resized(self.env.unwrapped.capture_rgb(), self.size)
