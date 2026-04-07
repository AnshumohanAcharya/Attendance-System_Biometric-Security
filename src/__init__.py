"""
src — Automated Attendance System package.

Modules
-------
face_detector     : Frame-level face bounding-box detection (HOG / CNN).
face_recognizer   : Student identity matching via 128-d face embeddings.
attendance_tracker: Per-student detection counting and presence logic.
report_generator  : CSV, HTML, and Excel report generation.
utils             : Shared helpers (logging, frame I/O, annotation).
"""
