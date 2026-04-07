# Automated Attendance System — Biometric (Face Recognition)

> **Enrol students via webcam, then mark attendance automatically in real time — no manual roll-call required.**

A Python desktop application that uses face recognition to identify registered students from a live camera feed, records attendance in a local SQLite database, and exports reports as CSV or HTML.

---

## Table of Contents

1. [Features](#features)
2. [System Architecture](#system-architecture)
3. [Codebase Structure](#codebase-structure)
4. [Methods & Technology](#methods--technology)
5. [Installation](#installation)
6. [Quick Start](#quick-start)
7. [Using the GUI](#using-the-gui)
8. [Configuration Reference](#configuration-reference)
9. [Sample Output](#sample-output)
10. [Troubleshooting](#troubleshooting)

---

## Features

| Feature | Details |
|---------|---------|
| Desktop GUI | Full PyQt5 interface — no browser needed |
| Camera Enrolment | Capture 5 embeddings per student directly from webcam |
| Live Attendance | Face recognition runs in real time from the camera feed |
| Session Management | Open / close named sessions; attendance is scoped per session |
| SQLite Persistence | All students, embeddings, sessions, and records stored locally |
| Semester Summary | Cumulative present / absent / % per student across all sessions |
| Report Export | CSV and styled HTML export from inside the app |
| Fully configurable | All recognition parameters tunable in `config/config.yaml` |

---

## System Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                     PyQt5 Desktop Application (app.py)               │
│                                                                      │
│  ┌───────────────────────────┐   ┌──────────────────────────────┐   │
│  │  LEFT PANEL               │   │  RIGHT PANEL                 │   │
│  │                           │   │                              │   │
│  │  Live Camera Feed         │   │  Session Management          │   │
│  │  (QLabel, 30 fps)         │   │  Open / Close named session  │   │
│  │                           │   │                              │   │
│  │  Enrol Student            │   │  Attendance Table            │   │
│  │  Name + Roll No. input    │   │  (live, updates per match)   │   │
│  │  [📷 Enrol via Camera]    │   │                              │   │
│  │   → 5 embeddings / 1 sec  │   │  [▶ Start] [⬛ Stop]         │   │
│  │                           │   │  [Export CSV] [Export HTML]  │   │
│  │  Registered Students list │   │                              │   │
│  │  [🗑 Delete Selected]     │   │  Semester Summary Table      │   │
│  └───────────────────────────┘   └──────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────────┘
        │                  ▲                         │
        │ frames           │ embeddings              │ mark_attendance()
        ▼                  │                         ▼
┌───────────────┐   ┌──────────────────┐   ┌─────────────────────────┐
│ FaceDetector  │   │ face_recognition │   │   DatabaseManager       │
│ (HOG, dlib)   │──▶│ face_encodings() │   │   SQLite WAL mode       │
│ bounding boxes│   │ 128-d embeddings │   │                         │
└───────────────┘   └──────────────────┘   │  students               │
                                           │  embeddings (BLOB)      │
                                           │  attendance_sessions    │
                                           │  attendance             │
                                           │  student_summary (VIEW) │
                                           └─────────────────────────┘
```

### How attendance is determined

1. The camera runs at ~30 fps; recognition is performed every `FRAME_SKIP` frames (default: 3).
2. Each sampled frame is resized by `resize_scale` (default: 0.75) before detection.
3. Detected face bounding boxes are scaled back to full resolution for encoding.
4. Each 128-d embedding is compared against all stored student embeddings using Euclidean distance.
5. A match is accepted if `distance ≤ tolerance` (default: 0.50).
6. On a match, `mark_attendance()` is called — duplicate calls within the same session are silently ignored by the DB.
7. Bounding boxes are persisted across non-detection frames so the overlay stays smooth.

---

## Codebase Structure

```
Attendance-System_Biometric-Security/
│
├── app.py                       ← Entry point — launch this to start the GUI
│
├── config/
│   └── config.yaml              ← All tunable recognition parameters
│
├── src/                         ← Core library package
│   ├── __init__.py
│   ├── database.py              ← SQLite manager (students, embeddings, sessions, attendance)
│   ├── face_detector.py         ← Wraps dlib HOG detection — returns bounding boxes
│   ├── report_generator.py      ← CSV and styled HTML report writers
│   └── utils.py                 ← Logging setup, frame annotation helpers
│
├── data/
│   ├── attendance.db            ← SQLite database (auto-created on first run)
│   ├── attendance/              ← Exported reports saved here
│   └── videos/
│       └── README.txt
│
├── requirements.txt
├── .gitignore
└── README.md
```

### Module responsibilities

| File | Responsibility |
|------|---------------|
| `app.py` | PyQt5 GUI — camera feed, enrolment, session management, live attendance, export |
| `src/database.py` | SQLite schema, CRUD for students/embeddings/sessions/attendance, summary view |
| `src/face_detector.py` | Wraps `face_recognition.face_locations()` — returns bounding boxes |
| `src/report_generator.py` | Formats and writes CSV / HTML reports |
| `src/utils.py` | Shared helpers: logging setup, frame annotation |

---

## Methods & Technology

### Face Detection
Uses the **face_recognition** library's HOG backend by default:

- **HOG + Linear SVM** (`model: "hog"`) — Fast on CPU; suitable for real-time webcam use.
- **CNN** (`model: "cnn"`) — More accurate under poor lighting / unusual angles; benefits from GPU.

### Face Recognition
Each face is represented as a **128-dimensional embedding** vector from a deep ResNet. Recognition computes the **Euclidean distance** between a live embedding and each stored student embedding:

$$\text{distance} = \|\mathbf{e}_{\text{live}} - \mathbf{e}_{\text{student}}\|_2$$

A face is matched if `distance ≤ tolerance`. Storing 5 embeddings per student (captured during enrolment at 1-second intervals) provides robustness to minor lighting and angle changes.

### Database Schema (SQLite)

```sql
students            (id, name, roll_number, created_at)
embeddings          (id, student_id, embedding BLOB, created_at)
attendance_sessions (id, label, opened_at, closed_at, is_active)
attendance          (id, student_id, session_id, marked_at, status)

VIEW student_attendance_summary
  → total_present, total_absent, attendance_percentage per student
```

### Libraries

| Library | Purpose |
|---------|---------|
| `face-recognition ≥ 1.3` | Face detection & 128-d embedding |
| `opencv-python ≥ 4.8` | Camera capture, frame ops |
| `PyQt5 ≥ 5.15` | Desktop GUI (no system Tk dependency) |
| `numpy ≥ 1.24` | Embedding distance computation |
| `PyYAML ≥ 6.0` | Configuration file parsing |
| `openpyxl ≥ 3.1` | Excel report generation |
| `dlib` (transitive) | Underlying ML models |

---

## Installation

### Prerequisites

- Python **3.8 – 3.11**
- A C++ compiler + **CMake** (needed to compile `dlib`):

  | OS | Command |
  |----|---------|
  | macOS | `brew install cmake` |
  | Ubuntu / Debian | `sudo apt install cmake build-essential python3-dev` |
  | Windows | [Download CMake installer](https://cmake.org/download/) |

### Step-by-step

```bash
# 1. Clone (or download) the repository
git clone <repo-url>
cd Attendance-System_Biometric-Security

# 2. Create and activate a virtual environment  (strongly recommended)
python -m venv venv
source venv/bin/activate          # macOS / Linux
# venv\Scripts\activate           # Windows

# 3. Install all Python dependencies
pip install -r requirements.txt
```

> **Note:** The first `pip install` compiles `dlib` from source and may take 5–15 minutes.

---

## Quick Start

```bash
source venv/bin/activate   # activate the venv
python app.py              # launch the GUI
```

That's it. On first run the SQLite database is created automatically at `data/attendance.db`.

To use a different camera or database path:

```bash
python app.py --camera 1
python app.py --db path/to/custom.db
```

---

## Using the GUI

### 1 — Enrol a student

1. Enter the student's **Name** and (optionally) **Roll No.** in the left panel.
2. Click **📷 Enrol via Camera**.
3. Face the camera; the app auto-captures 5 embeddings at 1-second intervals.
4. The student appears in the **Registered Students** list when done.

### 2 — Open a session

1. Type a label in the **Session** field (e.g. `CS101 — Lecture 3`).
2. Click **Open**. The banner turns green.

### 3 — Take attendance

1. Click **▶ Start Attendance**.
2. Recognised faces are marked in the **Today's Attendance** table in real time.
3. Click **⬛ Stop** when done.

### 4 — Export / close

- **Export CSV** — saves session attendance (or a full summary if no session is active).
- **Export HTML** — generates a styled report in `data/attendance/`.
- **Close** session via the **Close** button to freeze the record and update the semester summary.

### Deleting a student

Select their name in the **Registered Students** list and click **🗑 Delete Selected Student**. This removes the student and all their attendance history.

---

## Configuration Reference

All settings live in `config/config.yaml`. The GUI reads these on startup — edit the file and restart `app.py` to apply changes.

### `recognition`

| Key | Default | Description |
|-----|---------|-------------|
| `model` | `"hog"` | `"hog"` (fast, CPU) or `"cnn"` (accurate, GPU optional) |
| `tolerance` | `0.55` | Max embedding distance for a positive match (0.0 – 1.0) |
| `upsample_times` | `2` | Upsampling passes before detection — higher finds smaller/angled faces |
| `num_jitters` | `1` | Re-samples per encoding (higher = more accurate but slower) |
| `resize_scale` | `0.75` | Frame resize factor before detection |

### `database`

| Key | Default | Description |
|-----|---------|-------------|
| `path` | `data/attendance.db` | SQLite file path |

### `output`

| Key | Default | Description |
|-----|---------|-------------|
| `directory` | `data/attendance` | Where exported reports are saved |
| `formats` | `[csv, html, excel]` | Formats generated by `ReportGenerator` |
| `report_prefix` | `"attendance"` | Filename prefix (timestamp appended) |

### `logging`

| Key | Default | Description |
|-----|---------|-------------|
| `level` | `"INFO"` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |
| `save_log` | `true` | Persist log file |
| `log_file` | `data/attendance/system.log` | Log file path |

---

## Sample Output

After exporting, `data/attendance/` will contain:

```
data/attendance/
├── session_20260408_103022.csv         ← session attendance
├── summary_20260408_103022.csv         ← full semester summary
├── attendance_20260408_103022.html     ← styled HTML report (open in browser)
└── system.log
```

**HTML report includes:**
- Summary cards: Total / Present / Absent / Attendance Rate
- Per-student rows with status, confidence, and time marked

**Semester Summary table in the GUI (example):**

```
┌────────────┬──────────────────────┬─────────┬────────┬────────┐
│ Roll No.   │ Name                 │ Present │ Absent │  %     │
├────────────┼──────────────────────┼─────────┼────────┼────────┤
│ 2022BCY001 │ Alice Smith          │   18    │   2    │ 90.0%  │
│ 2022BCY002 │ Bob Johnson          │   12    │   8    │ 60.0%  │
│ 2022BCY003 │ Carol White          │    6    │  14    │ 30.0%  │
└────────────┴──────────────────────┴─────────┴────────┴────────┘
```

Percentages are colour-coded: green ≥ 75%, yellow ≥ 50%, red < 50%.

---

## Troubleshooting

### `dlib` fails to install

```bash
# macOS
brew install cmake
pip install dlib face-recognition

# Ubuntu
sudo apt install cmake build-essential python3-dev libopenblas-dev liblapack-dev
pip install dlib face-recognition
```

### Student not recognised during attendance

| Symptom | Fix |
|---------|-----|
| Face detected but shows "Unknown" | Lower `tolerance` (try `0.60`); re-enrol in the same lighting as attendance |
| Face not detected at all | Ensure only your face is in frame during enrolment; increase `upsample_times` to `3` |
| Works sometimes, not others | Consistent lighting is key — avoid backlit environments |

**Tips:**
- Enrol in the **same lighting conditions** as attendance. A bright daylight webcam and a dark registration photo will cause mismatches.
- Enrol with just one face visible in frame.
- If still failing, slightly raise `tolerance` in `config.yaml` (e.g. `0.60`).

### GUI doesn't launch

- Confirm you are inside the virtual environment: `source venv/bin/activate`
- Confirm PyQt5 is installed: `pip show PyQt5`
- macOS: if you see a Tk error, ensure you are **not** running `tkinter` — this app uses PyQt5 only.

### Camera not opening

```bash
# Try a different index
python app.py --camera 1
```

---

*Built with Python · face-recognition · OpenCV · PyQt5 · SQLite · dlib*
