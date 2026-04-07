"""
utils.py — Shared utility functions for the Attendance System.

Provides helpers for:
  - Logging configuration
  - Video metadata extraction
  - Frame resizing
  - Face annotation (bounding boxes + labels)
  - HUD overlay (FPS, progress bar)
  - Face snapshot saving
  - Duration formatting
"""

import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging(level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """
    Configure the root logger and return the system-wide logger instance.

    Parameters
    ----------
    level : str
        One of ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``.
    log_file : str, optional
        If provided, log output is also written to this file path.

    Returns
    -------
    logging.Logger
        The configured ``AttendanceSystem`` logger.
    """
    log_level = getattr(logging, level.upper(), logging.INFO)

    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stdout)]

    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s  [%(levelname)-8s]  %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )
    return logging.getLogger("AttendanceSystem")


# ─────────────────────────────────────────────────────────────────────────────
# Video helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_video_info(video_path: str) -> Dict:
    """
    Read basic metadata from a video file without loading frames.

    Parameters
    ----------
    video_path : str
        Absolute or relative path to the video file.

    Returns
    -------
    dict
        Keys: ``fps``, ``frame_count``, ``width``, ``height``, ``duration``.

    Raises
    ------
    ValueError
        If OpenCV cannot open the file.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    info["duration"] = info["frame_count"] / info["fps"] if info["fps"] > 0 else 0.0
    cap.release()
    return info


def resize_frame(frame: np.ndarray, scale: float) -> np.ndarray:
    """
    Resize a BGR frame by a uniform scale factor.

    Parameters
    ----------
    frame : np.ndarray
        Input BGR image.
    scale : float
        Scale factor in the range ``(0, 1]``.  ``1.0`` returns the original.

    Returns
    -------
    np.ndarray
        Resized frame.
    """
    if scale >= 1.0:
        return frame
    w = max(1, int(frame.shape[1] * scale))
    h = max(1, int(frame.shape[0] * scale))
    return cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)


# ─────────────────────────────────────────────────────────────────────────────
# Visual annotation
# ─────────────────────────────────────────────────────────────────────────────

def annotate_frame(
    frame: np.ndarray,
    face_locations: List[Tuple[int, int, int, int]],
    face_names: List[str],
    confidence_scores: List[float],
    scale: float = 1.0,
) -> np.ndarray:
    """
    Draw labelled bounding boxes around detected faces on a copy of the frame.

    Face locations are assumed to be in the *detection-resolution* coordinate
    system.  They are scaled back to the original frame resolution using
    ``scale``.

    Parameters
    ----------
    frame : np.ndarray
        Original (full-resolution) BGR frame.
    face_locations : list of (top, right, bottom, left)
        Face bounding boxes from the detector (small-frame coordinates).
    face_names : list of str
        Recognised name for each face (``"Unknown"`` if unrecognised).
    confidence_scores : list of float
        Match confidence percentage [0–100] for each face.
    scale : float
        The resize scale that was applied before detection.

    Returns
    -------
    np.ndarray
        Annotated copy of the frame.
    """
    annotated = frame.copy()

    for (top, right, bottom, left), name, conf in zip(
        face_locations, face_names, confidence_scores
    ):
        # Convert from detection-frame coordinates → original-frame coordinates
        top    = int(top    / scale)
        right  = int(right  / scale)
        bottom = int(bottom / scale)
        left   = int(left   / scale)

        # Green for known, red for unknown
        color = (34, 197, 94) if name != "Unknown" else (59, 130, 246)

        # Bounding rectangle
        cv2.rectangle(annotated, (left, top), (right, bottom), color, 2)

        # Label text
        label = f"{name}  {conf:.0f}%" if name != "Unknown" else "Unknown"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale, thickness = 0.5, 1
        (lw, lh), baseline = cv2.getTextSize(label, font, font_scale, thickness)

        # Filled label background
        label_top = bottom + 1
        cv2.rectangle(
            annotated,
            (left, label_top),
            (left + lw + 6, label_top + lh + baseline + 6),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            annotated,
            label,
            (left + 3, label_top + lh + 3),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    return annotated


def add_overlay(
    frame: np.ndarray,
    frame_num: int,
    total_frames: int,
    fps: float,
) -> np.ndarray:
    """
    Overlay a progress bar and FPS counter on the frame (in-place copy).

    Parameters
    ----------
    frame : np.ndarray
        BGR frame to annotate.
    frame_num : int
        Current frame index.
    total_frames : int
        Total frames in the video (used to compute progress).
    fps : float
        Current processing FPS.

    Returns
    -------
    np.ndarray
        Frame with HUD overlay.
    """
    overlay = frame.copy()
    h, w = frame.shape[:2]

    # ── Progress bar ─────────────────────────────────────────────────────────
    progress = frame_num / max(total_frames, 1)
    bar_x, bar_y, bar_h = 10, h - 18, 7
    bar_w = w - 20

    cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), cv2.FILLED)
    cv2.rectangle(
        overlay,
        (bar_x, bar_y),
        (bar_x + int(bar_w * progress), bar_y + bar_h),
        (34, 197, 94),
        cv2.FILLED,
    )

    # ── Text HUD ─────────────────────────────────────────────────────────────
    hud_color = (34, 197, 94)
    cv2.putText(overlay, f"FPS: {fps:.1f}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, hud_color, 1, cv2.LINE_AA)
    cv2.putText(overlay, f"Frame {frame_num}/{total_frames}", (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, hud_color, 1, cv2.LINE_AA)

    return overlay


# ─────────────────────────────────────────────────────────────────────────────
# Face snapshots
# ─────────────────────────────────────────────────────────────────────────────

def save_face_snapshot(
    frame: np.ndarray,
    location: Tuple[int, int, int, int],
    output_path: str,
    padding: int = 20,
) -> None:
    """
    Crop a face region from a frame and save it as a JPEG.

    Parameters
    ----------
    frame : np.ndarray
        Full-resolution BGR frame.
    location : (top, right, bottom, left)
        Face bounding box in *original-frame* coordinates.
    output_path : str
        Destination file path.
    padding : int
        Extra pixels to include around the face crop.
    """
    top, right, bottom, left = location
    # Clamp with padding
    top    = max(0, top    - padding)
    left   = max(0, left   - padding)
    bottom = min(frame.shape[0], bottom + padding)
    right  = min(frame.shape[1], right  + padding)

    face_img = frame[top:bottom, left:right]
    if face_img.size > 0:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, face_img)


# ─────────────────────────────────────────────────────────────────────────────
# Formatting
# ─────────────────────────────────────────────────────────────────────────────

def format_duration(seconds: float) -> str:
    """
    Convert a duration in seconds to ``HH:MM:SS`` or ``MM:SS`` string.

    Parameters
    ----------
    seconds : float
        Duration in seconds.

    Returns
    -------
    str
        Formatted duration string.
    """
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"
