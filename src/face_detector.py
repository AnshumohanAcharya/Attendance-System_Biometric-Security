"""
face_detector.py — Frame-level face bounding-box detection.

Wraps the ``face_recognition`` library's detection interface and exposes a
clean ``FaceDetector`` class that operates on OpenCV BGR frames.

Supported models
----------------
hog : Histogram of Oriented Gradients — fast, CPU-only.
cnn : Convolutional Neural Network   — more accurate, supports GPU.
"""

import logging
from typing import List, Tuple

import cv2
import face_recognition
import numpy as np


logger = logging.getLogger(__name__)

# Canonical type for a single face location: (top, right, bottom, left)
FaceLocation = Tuple[int, int, int, int]


class FaceDetector:
    """
    Detects human faces in BGR video frames.

    The detector converts each frame from BGR to RGB internally (as required
    by the ``face_recognition`` library) and returns bounding boxes in
    ``(top, right, bottom, left)`` order — matching the library convention.

    Parameters
    ----------
    model : str
        ``"hog"`` for speed (recommended for CPU-only environments) or
        ``"cnn"`` for higher accuracy (recommended when a GPU is available).
    upsample_times : int
        Number of upsampling passes before detection.  Higher values find
        smaller faces but increase processing time.  Default: ``1``.

    Examples
    --------
    >>> detector = FaceDetector(model="hog")
    >>> locations = detector.detect(bgr_frame)
    >>> # locations = [(top, right, bottom, left), ...]
    """

    VALID_MODELS = ("hog", "cnn")

    def __init__(self, model: str = "hog", upsample_times: int = 2) -> None:
        if model not in self.VALID_MODELS:
            raise ValueError(
                f"Invalid model '{model}'. Choose from: {self.VALID_MODELS}"
            )
        self.model = model
        self.upsample_times = upsample_times
        logger.info(
            "FaceDetector ready  |  model=%s  upsample=%d", model, upsample_times
        )

    def detect(self, frame: np.ndarray) -> List[FaceLocation]:
        """
        Locate all faces in a single BGR frame.

        Parameters
        ----------
        frame : np.ndarray
            BGR image (as returned by ``cv2.VideoCapture.read``).

        Returns
        -------
        list of (top, right, bottom, left)
            Bounding boxes for every detected face.  Empty list if none found.
        """
        # face_recognition expects a contiguous RGB array.
        # cv2.cvtColor always returns a C-contiguous buffer (unlike [:,:,::-1]).
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        locations: List[FaceLocation] = face_recognition.face_locations(
            rgb,
            number_of_times_to_upsample=self.upsample_times,
            model=self.model,
        )

        if locations:
            logger.debug("Detected %d face(s) in frame", len(locations))
        return locations
