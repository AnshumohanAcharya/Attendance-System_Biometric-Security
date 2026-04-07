#!/usr/bin/env python3
"""
app.py — PyQt5 GUI for the Automated Attendance System.
=========================================================
Rebuilt with PyQt5 to avoid macOS Tkinter version incompatibility.
"""

import argparse
import os
import sys
import time
from datetime import datetime

import cv2
import face_recognition
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QListWidget, QMainWindow,
    QMessageBox, QPushButton, QSizePolicy,
    QSplitter, QStatusBar, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from src.database import DatabaseManager
from src.face_detector import FaceDetector
from src.utils import setup_logging

TOLERANCE       = 0.50
ENROLL_SAMPLES  = 5
ENROLL_INTERVAL = 1.0
FRAME_SKIP      = 3
RESIZE_SCALE    = 0.75
CAMERA_W = 540
CAMERA_H = 390

C_BG      = "#1e293b"
C_PANEL   = "#0f172a"
C_ACCENT  = "#2563eb"
C_GREEN   = "#22c55e"
C_RED     = "#ef4444"
C_YELLOW  = "#f59e0b"
C_TEXT    = "#f1f5f9"
C_SUBTEXT = "#94a3b8"
C_ODD     = "#263248"
C_EVEN    = "#1e293b"


def _resize(frame, scale):
    if scale >= 1.0:
        return frame
    return cv2.resize(frame, (0, 0), fx=scale, fy=scale)


def _draw_box(frame, loc, name, conf):
    top, right, bottom, left = loc
    color = (34, 197, 94) if name != "Unknown" else (239, 68, 68)
    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
    label = f"{name}  {conf:.0f}%" if name != "Unknown" else "Unknown"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(label, font, 0.55, 1)
    cv2.rectangle(frame, (left, bottom + 1), (left + tw + 8, bottom + th + 10), color, cv2.FILLED)
    cv2.putText(frame, label, (left + 4, bottom + th + 6), font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def _match(enc, known, tolerance):
    if not known:
        return None, "Unknown", 0.0
    encs  = [k["embedding"] for k in known]
    dists = face_recognition.face_distance(encs, enc)
    idx   = int(np.argmin(dists))
    dist  = float(dists[idx])
    if dist <= tolerance:
        return known[idx]["student_id"], known[idx]["name"], (1 - dist) * 100
    return None, "Unknown", 0.0


def _btn(text, bg, parent=None):
    b = QPushButton(text, parent)
    b.setStyleSheet(
        f"QPushButton{{background:{bg};color:white;border:none;border-radius:5px;"
        f"padding:6px 14px;font-size:12px;font-weight:600;}}"
        f"QPushButton:hover{{opacity:0.85;}}"
        f"QPushButton:disabled{{background:#334155;color:#64748b;}}"
    )
    b.setCursor(QtGui.QCursor(Qt.PointingHandCursor))
    return b


def _lbl(text, size=12, bold=False, color=None, parent=None):
    l = QLabel(text, parent)
    w = "bold" if bold else "normal"
    c = color or C_TEXT
    l.setStyleSheet(f"color:{c};font-size:{size}px;font-weight:{w};background:transparent;")
    return l


def _inp(placeholder="", parent=None):
    e = QLineEdit(parent)
    e.setPlaceholderText(placeholder)
    e.setStyleSheet(
        f"background:#1e293b;color:{C_TEXT};border:1px solid #334155;"
        f"border-radius:4px;padding:5px 8px;font-size:12px;"
    )
    return e


def _table(cols, parent=None):
    t = QTableWidget(0, len(cols), parent)
    t.setHorizontalHeaderLabels(cols)
    t.setEditTriggers(QTableWidget.NoEditTriggers)
    t.setSelectionBehavior(QTableWidget.SelectRows)
    t.verticalHeader().setVisible(False)
    t.setShowGrid(False)
    t.setAlternatingRowColors(True)
    t.setStyleSheet(
        f"QTableWidget{{background:{C_EVEN};color:{C_TEXT};border:none;"
        f"alternate-background-color:{C_ODD};font-size:12px;}}"
        f"QHeaderView::section{{background:{C_ACCENT};color:white;padding:6px;"
        f"font-weight:bold;font-size:11px;border:none;}}"
        f"QTableWidget::item{{padding:4px 8px;}}"
        f"QTableWidget::item:selected{{background:#3b82f6;}}"
        f"QScrollBar:vertical{{background:{C_PANEL};width:8px;}}"
        f"QScrollBar::handle:vertical{{background:#475569;border-radius:4px;}}"
    )
    t.horizontalHeader().setStretchLastSection(True)
    return t


def _section(text):
    l = QLabel(text)
    l.setStyleSheet(
        f"color:{C_TEXT};font-size:13px;font-weight:bold;"
        f"padding:4px 0;border-bottom:1px solid #334155;background:transparent;"
    )
    return l


class AttendanceApp(QMainWindow):
    def __init__(self, db_path, camera_index):
        super().__init__()
        self.log      = setup_logging("INFO")
        self.db       = DatabaseManager(db_path)
        self.camera   = camera_index
        self.detector = FaceDetector(model="hog", upsample_times=2)

        self._mode        = "idle"
        self._frame_num   = 0
        self._known       = []
        self._last_locs   = []
        self._last_results = []

        self._enr_id    = 0
        self._enr_name  = ""
        self._enr_count = 0
        self._enr_last  = 0.0

        self._build_ui()
        self._reload_embeddings()
        self._refresh_student_list()
        self._refresh_summary()
        self._refresh_att_table()
        self._update_session_banner()

        self._cap = cv2.VideoCapture(self.camera)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self._cap.isOpened():
            QMessageBox.critical(self, "Camera Error", f"Cannot open camera {self.camera}.")

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._process_frame)
        self._timer.start(30)

        self._clock_timer = QTimer(self)
        self._clock_timer.timeout.connect(self._tick_clock)
        self._clock_timer.start(1000)
        self._tick_clock()

    # ── UI ─────────────────────────────────────────────────────────────────

    def _build_ui(self):
        self.setWindowTitle("Automated Attendance System")
        self.setMinimumSize(1150, 740)
        self.setStyleSheet(f"QMainWindow,QWidget{{background:{C_BG};}}")

        hdr = QWidget()
        hdr.setFixedHeight(54)
        hdr.setStyleSheet(f"background:{C_ACCENT};")
        hlay = QHBoxLayout(hdr)
        hlay.setContentsMargins(18, 0, 18, 0)
        t = QLabel("🎓  Automated Attendance System")
        t.setStyleSheet("color:white;font-size:18px;font-weight:bold;background:transparent;")
        hlay.addWidget(t)
        hlay.addStretch()
        self._lbl_date  = QLabel(); self._lbl_date.setStyleSheet("color:white;font-size:13px;font-weight:600;background:transparent;")
        self._lbl_clock = QLabel(); self._lbl_clock.setStyleSheet("color:white;font-size:13px;font-weight:600;background:transparent;")
        hlay.addWidget(self._lbl_date); hlay.addSpacing(12); hlay.addWidget(self._lbl_clock)

        body = QWidget()
        blay = QHBoxLayout(body)
        blay.setContentsMargins(10, 8, 10, 10)
        blay.setSpacing(8)

        spl = QSplitter(Qt.Horizontal)
        spl.setStyleSheet("QSplitter::handle{background:#334155;width:2px;}")
        spl.addWidget(self._build_left())
        spl.addWidget(self._build_right())
        spl.setSizes([580, 600])
        blay.addWidget(spl)

        root = QWidget()
        rlay = QVBoxLayout(root)
        rlay.setContentsMargins(0, 0, 0, 0)
        rlay.setSpacing(0)
        rlay.addWidget(hdr)
        rlay.addWidget(body)
        self.setCentralWidget(root)

        self._sb = QStatusBar()
        self._sb.setStyleSheet(f"background:{C_PANEL};color:{C_GREEN};font-size:12px;padding:2px 8px;")
        self.setStatusBar(self._sb)
        self._set_status("● IDLE — Enroll students and open a session to begin")

    def _build_left(self):
        p = QWidget()
        p.setStyleSheet(f"background:{C_PANEL};border-radius:8px;")
        lay = QVBoxLayout(p)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        self._cam_lbl = QLabel()
        self._cam_lbl.setFixedSize(CAMERA_W, CAMERA_H)
        self._cam_lbl.setStyleSheet("background:#000;border-radius:6px;")
        self._cam_lbl.setAlignment(Qt.AlignCenter)
        lay.addWidget(self._cam_lbl, alignment=Qt.AlignHCenter)

        lay.addWidget(_section("📷  Enroll New Student"))
        r1 = QHBoxLayout(); r1.addWidget(_lbl("Name:", 11, color=C_SUBTEXT))
        self._enr_name_inp = _inp("Full name"); r1.addWidget(self._enr_name_inp, 1); lay.addLayout(r1)
        r2 = QHBoxLayout(); r2.addWidget(_lbl("Roll No:", 11, color=C_SUBTEXT))
        self._enr_roll_inp = _inp("Roll number (optional)"); r2.addWidget(self._enr_roll_inp, 1); lay.addLayout(r2)
        self._enr_progress = _lbl("", 11, color=C_YELLOW); lay.addWidget(self._enr_progress)
        self._btn_enroll = _btn("📷  Enroll via Camera", C_ACCENT)
        self._btn_enroll.clicked.connect(self._start_enrollment); lay.addWidget(self._btn_enroll)

        lay.addWidget(_section("👥  Registered Students"))
        self._student_list = QListWidget()
        self._student_list.setFixedHeight(110)
        self._student_list.setStyleSheet(
            f"background:#1e293b;color:{C_TEXT};border:1px solid #334155;"
            f"border-radius:4px;font-size:12px;font-family:monospace;"
        )
        lay.addWidget(self._student_list)
        d = _btn("🗑  Delete Selected Student", C_RED)
        d.clicked.connect(self._delete_student); lay.addWidget(d)
        lay.addStretch()
        return p

    def _build_right(self):
        p = QWidget()
        p.setStyleSheet(f"background:{C_PANEL};border-radius:8px;")
        lay = QVBoxLayout(p)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        lay.addWidget(_section("📋  Session Management"))
        sr = QHBoxLayout()
        self._sess_inp = _inp("Session label  (e.g. CS101 - Lecture 1)"); sr.addWidget(self._sess_inp, 1)
        bo = _btn("Open", C_GREEN); bo.clicked.connect(self._open_session); sr.addWidget(bo)
        bc = _btn("Close", C_RED);  bc.clicked.connect(self._close_session); sr.addWidget(bc)
        lay.addLayout(sr)
        self._sess_banner = _lbl("No active session", 11, color=C_YELLOW); lay.addWidget(self._sess_banner)

        ah = QHBoxLayout()
        ah.addWidget(_section("📝  Today's Attendance")); ah.addStretch()
        self._present_lbl = _lbl("Present: 0", 11, color=C_GREEN); ah.addWidget(self._present_lbl)
        lay.addLayout(ah)
        self._att_table = _table(["Roll No.", "Name", "Time", "Status"])
        self._att_table.setMinimumHeight(160)
        self._att_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        lay.addWidget(self._att_table, 2)

        br = QHBoxLayout()
        self._btn_start = _btn("▶  Start Attendance", C_GREEN); self._btn_start.clicked.connect(self._start_attendance); br.addWidget(self._btn_start)
        self._btn_stop  = _btn("⬛  Stop", C_RED);              self._btn_stop.clicked.connect(self._stop_attendance);   br.addWidget(self._btn_stop)
        ec = _btn("Export CSV",  "#475569"); ec.clicked.connect(self._export_csv);  br.addWidget(ec)
        eh = _btn("Export HTML", "#475569"); eh.clicked.connect(self._export_html); br.addWidget(eh)
        lay.addLayout(br)

        sh = QHBoxLayout()
        sh.addWidget(_section("📊  Semester Summary")); sh.addStretch()
        rf = _btn("↻ Refresh", "#334155"); rf.clicked.connect(self._refresh_summary); sh.addWidget(rf)
        lay.addLayout(sh)
        self._sum_table = _table(["Roll No.", "Name", "Present", "Absent", "%"])
        self._sum_table.setMinimumHeight(140)
        self._sum_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        lay.addWidget(self._sum_table, 1)
        return p

    # ── Clock ──────────────────────────────────────────────────────────────

    def _tick_clock(self):
        n = datetime.now()
        self._lbl_date.setText(n.strftime("%d %b %Y"))
        self._lbl_clock.setText(n.strftime("%H : %M : %S"))

    # ── Camera ─────────────────────────────────────────────────────────────

    def _process_frame(self):
        if not self._cap or not self._cap.isOpened():
            return
        ret, frame = self._cap.read()
        if not ret:
            return
        self._frame_num += 1
        display = frame.copy()

        if self._mode == "enrolling":
            self._run_enrollment_frame(frame, display)
        elif self._mode == "attending":
            if self._frame_num % FRAME_SKIP == 0:
                self._run_recognition(frame)
            for loc, (sid, name, conf) in zip(self._last_locs, self._last_results):
                _draw_box(display, loc, name, conf)

        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(img).scaled(CAMERA_W, CAMERA_H, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._cam_lbl.setPixmap(pix)

    # ── Enrollment ─────────────────────────────────────────────────────────

    def _start_enrollment(self):
        name = self._enr_name_inp.text().strip()
        roll = self._enr_roll_inp.text().strip() or None
        if not name:
            QMessageBox.warning(self, "Missing Name", "Enter the student's full name."); return
        self._enr_id    = self.db.add_student(name, roll_number=roll)
        self._enr_name  = name
        self._enr_count = 0
        self._enr_last  = 0.0
        self._mode      = "enrolling"
        self._btn_enroll.setEnabled(False)
        self._enr_progress.setText(f"Look at the camera…  0 / {ENROLL_SAMPLES}")
        self._set_status(f"📷  Enrolling '{name}' — look at the camera…", C_YELLOW)

    def _run_enrollment_frame(self, frame, display):
        small    = _resize(frame, RESIZE_SCALE)
        rgb_full = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locs     = self.detector.detect(small)
        if len(locs) == 1:
            s = RESIZE_SCALE
            t, r, b, l = locs[0]
            fl = (int(t/s), int(r/s), int(b/s), int(l/s))
            cv2.rectangle(display, (fl[3], fl[0]), (fl[1], fl[2]), (34, 197, 94), 2)
            cv2.putText(display, f"Capturing {self._enr_count}/{ENROLL_SAMPLES}",
                        (fl[3], max(fl[0]-8, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (34, 197, 94), 2)
            now = time.time()
            if now - self._enr_last >= ENROLL_INTERVAL:
                encs = face_recognition.face_encodings(rgb_full, [fl])
                if encs:
                    self.db.add_embedding(self._enr_id, encs[0])
                    self._enr_count += 1
                    self._enr_last   = now
                    self._enr_progress.setText(f"✓ Captured {self._enr_count} / {ENROLL_SAMPLES}")
                    if self._enr_count >= ENROLL_SAMPLES:
                        self._finish_enrollment()
        else:
            msg = "Ensure exactly 1 face is visible" if locs else "No face detected"
            cv2.putText(display, msg, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (59, 130, 246), 2)

    def _finish_enrollment(self):
        name = self._enr_name
        self._mode = "idle"
        self._btn_enroll.setEnabled(True)
        self._enr_progress.setText(f"✅  {name} enrolled successfully!")
        self._enr_name_inp.clear(); self._enr_roll_inp.clear()
        self._reload_embeddings(); self._refresh_student_list(); self._refresh_summary()
        self._set_status(f"✅  '{name}' enrolled — {ENROLL_SAMPLES} embeddings saved.", C_GREEN)
        self.log.info("Enrolled: %s (id=%d)", name, self._enr_id)

    # ── Attendance ─────────────────────────────────────────────────────────

    def _start_attendance(self):
        sess = self.db.get_active_session()
        if sess is None:
            QMessageBox.warning(self, "No Session", "Open a session before taking attendance."); return
        if not self._known:
            QMessageBox.warning(self, "No Students", "Enroll at least one student first."); return
        self._mode = "attending"
        self._set_status(f"▶  Marking attendance — {sess['label']}", C_GREEN)

    def _stop_attendance(self):
        self._mode = "idle"
        self._last_locs = []; self._last_results = []
        self._set_status("⬛  Attendance stopped.", C_SUBTEXT)

    def _run_recognition(self, frame):
        small    = _resize(frame, RESIZE_SCALE)
        rgb_full = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locs     = self.detector.detect(small)
        if not locs:
            self._last_locs = []; self._last_results = []; return
        s = RESIZE_SCALE
        full_locs = [(int(t/s), int(r/s), int(b/s), int(l/s)) for (t, r, b, l) in locs]
        encs  = face_recognition.face_encodings(rgb_full, full_locs)
        sess  = self.db.get_active_session()
        results = []
        marked  = False
        for enc, fl in zip(encs, full_locs):
            sid, name, conf = _match(enc, self._known, TOLERANCE)
            results.append((sid, name, conf))
            if sid and sess:
                ok, _ = self.db.mark_attendance(sid, sess["id"])
                if ok:
                    self.log.info("PRESENT: %s  conf=%.1f%%", name, conf)
                    marked = True
        self._last_locs = full_locs; self._last_results = results
        if marked:
            self._refresh_att_table()

    # ── Session ────────────────────────────────────────────────────────────

    def _open_session(self):
        label = self._sess_inp.text().strip() or None
        ok, sess, msg = self.db.open_session(label)
        if ok:
            self._sess_inp.clear(); self._update_session_banner(); self._refresh_att_table()
            self._set_status(f"📋  {msg}", C_GREEN)
        else:
            QMessageBox.warning(self, "Session", msg)

    def _close_session(self):
        ok, sess, msg = self.db.close_active_session()
        if ok:
            self._stop_attendance(); self._update_session_banner(); self._refresh_summary()
            self._set_status(f"📋  {msg}", C_SUBTEXT)
        else:
            QMessageBox.warning(self, "Session", msg)

    def _update_session_banner(self):
        sess = self.db.get_active_session()
        if sess:
            self._sess_banner.setText(f"● Active: {sess['label']}")
            self._sess_banner.setStyleSheet(f"color:{C_GREEN};font-size:11px;background:transparent;")
        else:
            self._sess_banner.setText("No active session")
            self._sess_banner.setStyleSheet(f"color:{C_YELLOW};font-size:11px;background:transparent;")

    # ── Tables ─────────────────────────────────────────────────────────────

    def _refresh_att_table(self):
        self._att_table.setRowCount(0)
        sess = self.db.get_active_session()
        self._update_session_banner()
        if sess is None:
            self._present_lbl.setText("Present: 0"); return
        records = self.db.get_session_attendance(sess["id"])
        self._present_lbl.setText(f"Present: {len(records)}")
        for rec in records:
            row = self._att_table.rowCount(); self._att_table.insertRow(row)
            for col, val in enumerate([rec["roll_number"] or "—", rec["name"], rec["time"], rec["status"]]):
                item = QTableWidgetItem(str(val)); item.setTextAlignment(Qt.AlignCenter)
                if col == 3: item.setForeground(QColor(C_GREEN))
                self._att_table.setItem(row, col, item)
        self._att_table.scrollToBottom()

    def _refresh_summary(self):
        self._sum_table.setRowCount(0)
        for s in self.db.get_all_student_summaries():
            row = self._sum_table.rowCount(); self._sum_table.insertRow(row)
            pct = s["attendance_percentage"]
            pc  = C_GREEN if pct >= 75 else C_YELLOW if pct >= 50 else C_RED
            for col, (val, clr) in enumerate([
                (s["roll_number"] or "—", C_TEXT), (s["name"], C_TEXT),
                (s["total_present"], C_GREEN), (s["total_absent"], C_RED),
                (f"{pct:.1f}%", pc),
            ]):
                item = QTableWidgetItem(str(val)); item.setTextAlignment(Qt.AlignCenter)
                item.setForeground(QColor(clr)); self._sum_table.setItem(row, col, item)

    def _refresh_student_list(self):
        self._student_list.clear(); self._student_db_ids = []
        for s in self.db.get_all_students():
            roll = s["roll_number"] or "—"
            self._student_list.addItem(f"[{roll}]  {s['name']}")
            self._student_db_ids.append(s["id"])

    # ── Student delete ─────────────────────────────────────────────────────

    def _delete_student(self):
        items = self._student_list.selectedItems()
        if not items:
            QMessageBox.information(self, "Delete", "Select a student from the list first."); return
        idx  = self._student_list.row(items[0])
        name = items[0].text()
        if QMessageBox.question(self, "Delete Student", f"Delete {name} and all their attendance records?",
                                QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        self.db.delete_student(self._student_db_ids[idx])
        self._reload_embeddings(); self._refresh_student_list()
        self._refresh_summary(); self._refresh_att_table()

    # ── Embeddings ─────────────────────────────────────────────────────────

    def _reload_embeddings(self):
        self._known = self.db.get_all_embeddings()
        self.log.info("Loaded %d embedding(s).", len(self._known))

    # ── Export ─────────────────────────────────────────────────────────────

    def _export_csv(self):
        sess = self.db.get_active_session()
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        if sess:
            path = f"data/attendance/session_{ts}.csv"; n = self.db.export_session_csv(sess["id"], path)
        else:
            path = f"data/attendance/summary_{ts}.csv"; n = self.db.export_summary_csv(path)
        QMessageBox.information(self, "Exported", f"CSV saved ({n} records):\n{os.path.abspath(path)}")

    def _export_html(self):
        from src.report_generator import ReportGenerator
        sess    = self.db.get_active_session()
        records = self.db.get_session_attendance(sess["id"]) if sess else []
        students = self.db.get_all_students()
        att_rows = []
        for s in students:
            hit = next((r for r in records if r["name"] == s["name"]), None)
            att_rows.append({
                "student_id": str(s["id"]), "name": s["name"],
                "status": "Present" if hit else "Absent",
                "detection_count": 1 if hit else 0,
                "avg_confidence": 0.0, "max_confidence": 0.0,
                "first_seen": hit["time"] if hit else "—",
                "last_seen":  hit["time"] if hit else "—",
                "face_snapshot": None,
            })
        summary = {"frames_processed": "—", "total_detections": len(records), "min_detections": 1}
        meta    = {"date": datetime.now().strftime("%B %d, %Y"), "video_name": "Live Camera",
                   "course_name": sess["label"] if sess else ""}
        gen  = ReportGenerator("data/attendance")
        path = gen.generate_html(att_rows, summary, meta)
        QMessageBox.information(self, "Exported", f"HTML report saved:\n{os.path.abspath(path)}")

    # ── Utility ────────────────────────────────────────────────────────────

    def _set_status(self, text, color=None):
        c = color or C_GREEN
        self._sb.setStyleSheet(f"background:{C_PANEL};color:{c};font-size:12px;padding:2px 8px;")
        self._sb.showMessage(text)

    def closeEvent(self, event):
        self._mode = "idle"; self._timer.stop()
        if self._cap: self._cap.release()
        event.accept()


def parse_args():
    p = argparse.ArgumentParser(prog="app.py", description="Attendance System — PyQt5 GUI")
    p.add_argument("--db",     default="data/attendance.db")
    p.add_argument("--camera", default=0, type=int)
    return p.parse_args()


def main():
    args = parse_args()
    app  = QApplication(sys.argv)
    app.setStyle("Fusion")
    win  = AttendanceApp(db_path=args.db, camera_index=args.camera)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
