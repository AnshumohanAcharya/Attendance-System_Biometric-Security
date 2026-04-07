"""
report_generator.py — CSV, HTML, and Excel attendance report generation.

All three formats are produced from the same attendance data structure so
that the caller never needs to format data differently per output type.

Output filenames are automatically timestamped to prevent overwrites.
"""

import csv
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class ReportGenerator:
    """
    Generates attendance reports in CSV, styled HTML, and Excel formats.

    Parameters
    ----------
    output_dir : str
        Directory where all report files will be written.
    report_prefix : str
        Filename prefix applied before the auto-generated timestamp.

    Examples
    --------
    >>> gen = ReportGenerator("data/attendance", report_prefix="attendance")
    >>> paths = gen.generate_all(attendance, summary, formats=["csv", "html", "excel"])
    """

    def __init__(self, output_dir: str, report_prefix: str = "attendance") -> None:
        self.output_dir = Path(output_dir)
        self.report_prefix = report_prefix
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("ReportGenerator ready  |  output=%s", self.output_dir)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _timestamped_path(self, extension: str) -> str:
        """Return a path like ``<output_dir>/<prefix>_20260407_153002.csv``."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return str(self.output_dir / f"{self.report_prefix}_{ts}.{extension}")

    @staticmethod
    def _count_present(attendance: List[Dict]) -> int:
        return sum(1 for r in attendance if r["status"] == "Present")

    # ── CSV ───────────────────────────────────────────────────────────────────

    def generate_csv(
        self,
        attendance: List[Dict],
        metadata: Optional[Dict] = None,   # noqa: ARG002  (reserved for future use)
    ) -> str:
        """
        Write a flat CSV file with one row per student.

        Columns
        -------
        student_id, name, status, detection_count,
        avg_confidence, max_confidence, first_seen, last_seen

        Parameters
        ----------
        attendance : list of dict
        metadata : dict, optional

        Returns
        -------
        str
            Absolute path to the generated CSV file.
        """
        path = self._timestamped_path("csv")
        fields = [
            "student_id", "name", "status", "detection_count",
            "avg_confidence", "max_confidence", "first_seen", "last_seen",
        ]

        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(attendance)

        logger.info("CSV  report  →  %s", path)
        return path

    # ── HTML ──────────────────────────────────────────────────────────────────

    def generate_html(
        self,
        attendance: List[Dict],
        summary: Dict,
        metadata: Optional[Dict] = None,
    ) -> str:
        """
        Generate a responsive, styled HTML report.

        Features
        --------
        - Summary stat cards (total / present / absent / rate).
        - Colour-coded attendance table (green = Present, red = Absent).
        - Inline confidence bars.
        - Face-snapshot thumbnails (relative paths from output directory).
        - Fully self-contained — no external CDN required.

        Parameters
        ----------
        attendance : list of dict
        summary : dict
        metadata : dict, optional
            Recognised keys: ``date``, ``video_name``, ``course_name``.

        Returns
        -------
        str
            Absolute path to the generated HTML file.
        """
        meta = metadata or {}
        date_str   = meta.get("date",        datetime.now().strftime("%B %d, %Y"))
        video_name = meta.get("video_name",  "N/A")
        course     = meta.get("course_name", "")

        present_count = self._count_present(attendance)
        absent_count  = len(attendance) - present_count
        rate          = (present_count / len(attendance) * 100) if attendance else 0.0

        # ── Build table rows ──────────────────────────────────────────────────
        rows_html = ""
        for idx, rec in enumerate(attendance, 1):
            status       = rec["status"]
            row_cls      = "row-p" if status == "Present" else "row-a"
            badge_cls    = "badge-p" if status == "Present" else "badge-a"
            badge_label  = "✓ Present" if status == "Present" else "✗ Absent"

            # Snapshot thumbnail
            snap_html = ""
            snap = rec.get("face_snapshot")
            if snap and os.path.exists(snap):
                rel = os.path.relpath(snap, str(self.output_dir))
                snap_html = (
                    f'<img src="{rel}" class="thumb" '
                    f'alt="{rec["name"]}" title="{rec["name"]}" />'
                )
            else:
                snap_html = '<span class="no-photo">—</span>'

            # Confidence bar
            avg_conf = rec.get("avg_confidence", 0)
            if avg_conf and avg_conf > 0:
                bar_color = (
                    "#22c55e" if avg_conf >= 70
                    else "#f59e0b" if avg_conf >= 50
                    else "#ef4444"
                )
                conf_html = (
                    f'<div class="bar-wrap" title="{avg_conf:.1f}%">'
                    f'  <div class="bar" style="width:{min(avg_conf,100):.0f}%;background:{bar_color}"></div>'
                    f'  <span class="bar-label">{avg_conf:.1f}%</span>'
                    f'</div>'
                )
            else:
                conf_html = '<span class="mute">—</span>'

            rows_html += f"""
            <tr class="{row_cls}">
              <td class="tc">{idx}</td>
              <td class="tc">{snap_html}</td>
              <td><strong>{rec['student_id']}</strong></td>
              <td>{rec['name']}</td>
              <td class="tc"><span class="badge {badge_cls}">{badge_label}</span></td>
              <td class="tc">{rec['detection_count']}</td>
              <td>{conf_html}</td>
              <td class="tc">{rec['first_seen']}</td>
              <td class="tc">{rec['last_seen']}</td>
            </tr>"""

        # ── Full HTML ─────────────────────────────────────────────────────────
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Attendance Report — {date_str}</title>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}

    body {{
      font-family: 'Segoe UI', system-ui, Arial, sans-serif;
      background: #f1f5f9;
      color: #1e293b;
      padding: 2rem;
      min-height: 100vh;
    }}

    .container {{ max-width: 1120px; margin: 0 auto; }}

    /* ── Header ─────────────────────────────────────────────────────────── */
    .header {{
      background: linear-gradient(135deg, #1e3a5f 0%, #2563eb 100%);
      color: #fff;
      border-radius: 14px;
      padding: 2rem 2.5rem;
      margin-bottom: 1.75rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
      box-shadow: 0 4px 24px rgba(37,99,235,.25);
    }}
    .header h1 {{ font-size: 1.75rem; font-weight: 700; letter-spacing: .3px; }}
    .header .sub {{ font-size: .875rem; opacity: .85; margin-top: .4rem; line-height: 1.6; }}
    .header .icon {{ font-size: 3rem; opacity: .9; }}

    /* ── Stat cards ─────────────────────────────────────────────────────── */
    .cards {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 1rem;
      margin-bottom: 1.75rem;
    }}
    .card {{
      background: #fff;
      border-radius: 12px;
      padding: 1.25rem 1.5rem;
      text-align: center;
      box-shadow: 0 1px 6px rgba(0,0,0,.07);
    }}
    .card .val {{ font-size: 2.2rem; font-weight: 700; line-height: 1; }}
    .card .lbl {{ font-size: .78rem; color: #64748b; margin-top: .35rem; text-transform: uppercase; letter-spacing: .6px; }}
    .card.c-total  .val {{ color: #1e3a5f; }}
    .card.c-pres   .val {{ color: #16a34a; }}
    .card.c-abs    .val {{ color: #dc2626; }}
    .card.c-rate   .val {{ color: #2563eb; }}

    /* ── Table wrapper ──────────────────────────────────────────────────── */
    .table-card {{
      background: #fff;
      border-radius: 12px;
      box-shadow: 0 1px 6px rgba(0,0,0,.07);
      overflow: hidden;
    }}
    .table-top {{
      padding: 1.1rem 1.5rem;
      border-bottom: 1px solid #e2e8f0;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    .table-top h2 {{ font-size: 1rem; color: #1e3a5f; font-weight: 600; }}
    .table-top .info {{ font-size: .8rem; color: #94a3b8; }}
    .tbl-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; }}
    thead {{ background: #f8fafc; }}
    th {{
      padding: .75rem 1rem;
      font-size: .72rem;
      text-transform: uppercase;
      letter-spacing: .7px;
      color: #64748b;
      font-weight: 600;
      border-bottom: 2px solid #e2e8f0;
      white-space: nowrap;
    }}
    td {{
      padding: .75rem 1rem;
      font-size: .875rem;
      border-bottom: 1px solid #f1f5f9;
      vertical-align: middle;
    }}
    tr:last-child td {{ border-bottom: none; }}
    tr.row-p:hover {{ background: #f0fdf4; }}
    tr.row-a:hover {{ background: #fff5f5; }}
    .tc {{ text-align: center; }}
    .mute {{ color: #94a3b8; }}

    /* ── Badge ──────────────────────────────────────────────────────────── */
    .badge {{
      display: inline-block;
      padding: .25rem .75rem;
      border-radius: 9999px;
      font-size: .75rem;
      font-weight: 600;
      letter-spacing: .2px;
    }}
    .badge-p {{ background: #dcfce7; color: #15803d; }}
    .badge-a {{ background: #fee2e2; color: #b91c1c; }}

    /* ── Photo thumb ────────────────────────────────────────────────────── */
    .thumb {{
      width: 38px;
      height: 38px;
      border-radius: 50%;
      object-fit: cover;
      border: 2px solid #e2e8f0;
    }}
    .no-photo {{ color: #cbd5e1; font-size: 1.1rem; }}

    /* ── Confidence bar ─────────────────────────────────────────────────── */
    .bar-wrap {{
      position: relative;
      background: #e2e8f0;
      border-radius: 6px;
      height: 20px;
      min-width: 90px;
      overflow: hidden;
    }}
    .bar {{ height: 100%; border-radius: 6px; }}
    .bar-label {{
      position: absolute;
      inset: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: .7rem;
      font-weight: 600;
      color: #1e293b;
    }}

    /* ── Footer ─────────────────────────────────────────────────────────── */
    .footer {{
      text-align: center;
      margin-top: 1.5rem;
      font-size: .78rem;
      color: #94a3b8;
    }}

    @media (max-width: 700px) {{
      body {{ padding: 1rem; }}
      .cards {{ grid-template-columns: 1fr 1fr; }}
      .header {{ flex-direction: column; text-align: center; gap: .75rem; }}
    }}
  </style>
</head>
<body>
<div class="container">

  <!-- Header -->
  <div class="header">
    <div>
      <h1>&#127979; Attendance Report</h1>
      <div class="sub">
        {f'<strong>{course}</strong> &nbsp;&bull;&nbsp; ' if course else ''}
        {date_str}
        &nbsp;&bull;&nbsp; Source: <em>{video_name}</em>
        <br/>
        Frames processed: <strong>{summary.get('frames_processed', '—')}</strong>
        &nbsp;&bull;&nbsp;
        Total detections: <strong>{summary.get('total_detections', '—')}</strong>
      </div>
    </div>
    <div class="icon">&#128100;</div>
  </div>

  <!-- Stat cards -->
  <div class="cards">
    <div class="card c-total">
      <div class="val">{len(attendance)}</div>
      <div class="lbl">Total Students</div>
    </div>
    <div class="card c-pres">
      <div class="val">{present_count}</div>
      <div class="lbl">Present</div>
    </div>
    <div class="card c-abs">
      <div class="val">{absent_count}</div>
      <div class="lbl">Absent</div>
    </div>
    <div class="card c-rate">
      <div class="val">{rate:.1f}%</div>
      <div class="lbl">Attendance Rate</div>
    </div>
  </div>

  <!-- Attendance table -->
  <div class="table-card">
    <div class="table-top">
      <h2>Student Attendance Details</h2>
      <span class="info">Sorted by Student ID &nbsp;&bull;&nbsp; Min detections: {summary.get('min_detections', '—')}</span>
    </div>
    <div class="tbl-wrap">
      <table>
        <thead>
          <tr>
            <th class="tc">#</th>
            <th class="tc">Photo</th>
            <th>Student ID</th>
            <th>Name</th>
            <th class="tc">Status</th>
            <th class="tc">Detections</th>
            <th>Avg Confidence</th>
            <th class="tc">First Seen</th>
            <th class="tc">Last Seen</th>
          </tr>
        </thead>
        <tbody>
          {rows_html}
        </tbody>
      </table>
    </div>
  </div>

  <div class="footer">
    Generated by Automated Attendance System &mdash;
    {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
  </div>

</div>
</body>
</html>"""

        path = self._timestamped_path("html")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(html)
        logger.info("HTML report  →  %s", path)
        return path

    # ── Excel ─────────────────────────────────────────────────────────────────

    def generate_excel(
        self,
        attendance: List[Dict],
        summary: Dict,
        metadata: Optional[Dict] = None,
    ) -> Optional[str]:
        """
        Generate a formatted Excel (.xlsx) report using *openpyxl*.

        Returns ``None`` and logs a warning if *openpyxl* is not installed.

        Includes
        --------
        - Title and summary banner rows.
        - Colour-coded data rows (green = Present, red = Absent).
        - Frozen header rows and auto-sized columns.

        Parameters
        ----------
        attendance : list of dict
        summary : dict
        metadata : dict, optional

        Returns
        -------
        str or None
        """
        try:
            import openpyxl
            from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
            from openpyxl.utils import get_column_letter
        except ImportError:
            logger.warning(
                "openpyxl not installed — skipping Excel report.  "
                "Install it with:  pip install openpyxl"
            )
            return None

        meta          = metadata or {}
        date_str      = meta.get("date",        datetime.now().strftime("%B %d, %Y"))
        course        = meta.get("course_name", "Attendance Report")
        present_count = self._count_present(attendance)
        absent_count  = len(attendance) - present_count
        rate          = (present_count / len(attendance) * 100) if attendance else 0.0

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Attendance"

        # ── Style definitions ─────────────────────────────────────────────────
        hdr_fill   = PatternFill("solid", fgColor="1E3A5F")
        hdr_font   = Font(color="FFFFFF", bold=True, size=10)
        pres_fill  = PatternFill("solid", fgColor="DCFCE7")
        abs_fill   = PatternFill("solid", fgColor="FEE2E2")
        thin_side  = Side(style="thin", color="E2E8F0")
        thin_bord  = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
        center     = Alignment(horizontal="center", vertical="center")
        vcenter    = Alignment(vertical="center")

        # ── Row 1: Title ──────────────────────────────────────────────────────
        ws.merge_cells("A1:I1")
        c = ws["A1"]
        c.value     = f"{course} — Attendance Report ({date_str})"
        c.font      = Font(bold=True, size=13, color="1E3A5F")
        c.alignment = center
        ws.row_dimensions[1].height = 28

        # ── Row 2: Summary bar ────────────────────────────────────────────────
        ws.merge_cells("A2:I2")
        c = ws["A2"]
        c.value = (
            f"Total: {len(attendance)}  |  Present: {present_count}  |  "
            f"Absent: {absent_count}  |  Attendance Rate: {rate:.1f}%"
        )
        c.font      = Font(italic=True, color="475569", size=9)
        c.alignment = center
        ws.row_dimensions[2].height = 16

        # ── Row 3: Column headers ─────────────────────────────────────────────
        headers    = ["#", "Student ID", "Name", "Status",
                      "Detections", "Avg Conf (%)", "Max Conf (%)",
                      "First Seen", "Last Seen"]
        col_widths = [5, 14, 24, 12, 13, 15, 15, 12, 12]

        for ci, (hdr, w) in enumerate(zip(headers, col_widths), 1):
            cell            = ws.cell(row=3, column=ci, value=hdr)
            cell.font       = hdr_font
            cell.fill       = hdr_fill
            cell.alignment  = center
            cell.border     = thin_bord
            ws.column_dimensions[get_column_letter(ci)].width = w
        ws.row_dimensions[3].height = 18

        # ── Data rows ─────────────────────────────────────────────────────────
        for ri, rec in enumerate(attendance, 4):
            fill = pres_fill if rec["status"] == "Present" else abs_fill
            row = [
                ri - 3,
                rec["student_id"],
                rec["name"],
                rec["status"],
                rec["detection_count"],
                rec["avg_confidence"],
                rec["max_confidence"],
                rec["first_seen"],
                rec["last_seen"],
            ]
            for ci, val in enumerate(row, 1):
                cell           = ws.cell(row=ri, column=ci, value=val)
                cell.fill      = fill
                cell.border    = thin_bord
                cell.alignment = center if ci != 3 else vcenter
            ws.row_dimensions[ri].height = 16

        ws.freeze_panes = "A4"

        path = self._timestamped_path("xlsx")
        wb.save(path)
        logger.info("Excel report →  %s", path)
        return path

    # ── Combined ──────────────────────────────────────────────────────────────

    def generate_all(
        self,
        attendance: List[Dict],
        summary: Dict,
        formats: List[str],
        metadata: Optional[Dict] = None,
    ) -> Dict[str, str]:
        """
        Generate reports in every requested format.

        Parameters
        ----------
        attendance : list of dict
        summary : dict
        formats : list of str
            Any subset of ``["csv", "html", "excel"]``.
        metadata : dict, optional

        Returns
        -------
        dict
            Maps each successfully generated format to its absolute output path.
        """
        # Embed min_detections in summary so the HTML report can display it
        paths: Dict[str, str] = {}

        if "csv" in formats:
            paths["csv"] = self.generate_csv(attendance, metadata)

        if "html" in formats:
            paths["html"] = self.generate_html(attendance, summary, metadata)

        if "excel" in formats:
            p = self.generate_excel(attendance, summary, metadata)
            if p:
                paths["excel"] = p

        return paths
