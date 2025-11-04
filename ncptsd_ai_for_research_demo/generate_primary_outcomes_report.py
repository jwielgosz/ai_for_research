#!/usr/bin/env python3
"""
Generate a markdown report summarizing primary outcomes for the AMIE-PTSD pilot simulation,
and output HTML and Word variants when dependencies are available.

Primary domains: feasibility (recruitment, retention, engagement), acceptability (TAM),
and usability (System Usability Scale). The report expects CSV outputs produced by
simulate_amie_ptsd_data.py.
"""

from __future__ import annotations

import argparse
import html
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

try:  # pragma: no cover - optional dependency
    import markdown as md_lib
except ImportError:  # pragma: no cover - optional dependency
    md_lib = None

try:  # pragma: no cover - optional dependency
    from docx import Document  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    Document = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize AMIE-PTSD primary outcomes in a markdown report and optional exports."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("simulated_data"),
        help="Directory containing simulated CSV files (default: ./simulated_data).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("primary_outcomes_report.md"),
        help="Path to write the markdown report (default: ./primary_outcomes_report.md).",
    )
    parser.add_argument(
        "--html-output",
        type=Path,
        default=None,
        help="Optional path for an HTML version; defaults to the markdown path with a .html suffix.",
    )
    parser.add_argument(
        "--docx-output",
        type=Path,
        default=None,
        help="Optional path for a Word (.docx) version; defaults to the markdown path with a .docx suffix.",
    )
    return parser.parse_args()


def load_data(data_dir: Path) -> Dict[str, pd.DataFrame]:
    files = {
        "roster": data_dir / "clinician_roster.csv",
        "engagement": data_dir / "weekly_engagement.csv",
        "surveys": data_dir / "survey_responses.csv",
        "metadata": data_dir / "simulation_metadata.json",
    }
    missing = [name for name, path in files.items() if not path.exists()]
    if missing:
        missing_str = ", ".join(missing)
        raise FileNotFoundError(f"Required file(s) missing in {data_dir}: {missing_str}")

    roster = pd.read_csv(files["roster"])
    engagement = pd.read_csv(files["engagement"])
    surveys = pd.read_csv(files["surveys"])
    with open(files["metadata"], "r", encoding="utf-8") as fh:
        metadata = json.load(fh)

    return {"roster": roster, "engagement": engagement, "surveys": surveys, "metadata": metadata}


def summarize_feasibility(
    roster: pd.DataFrame,
    engagement: pd.DataFrame,
    metadata: Dict[str, object],
) -> List[Dict[str, object]]:
    target_enrollment = metadata.get("target_enrollment", len(roster))
    recruitment_rate = len(roster) / target_enrollment if target_enrollment else np.nan

    retention_rate = roster["retained_end_of_trial"].mean()

    intervention_weeks = engagement[engagement["study_phase"] == "Intervention"].copy()
    if "weekly_use_rate" not in engagement.columns:
        weekly_use = (
            intervention_weeks.assign(has_session=intervention_weeks["sessions_completed"] > 0)
            .groupby("clinician_id")["has_session"]
            .mean()
        )
    else:
        weekly_use = engagement.groupby("clinician_id")["weekly_use_rate"].first()
    weekly_use_avg = weekly_use.mean()
    weekly_use_threshold = (weekly_use >= 0.5).mean()

    engagement_freq = intervention_weeks["sessions_completed"].mean()

    feasibility_rows = [
        {
            "metric": "Recruitment Rate",
            "estimate": recruitment_rate,
            "success_criterion": "≥ 0.80",
            "meets": recruitment_rate >= 0.80,
        },
        {
            "metric": "Retention Rate",
            "estimate": retention_rate,
            "success_criterion": "≥ 0.75",
            "meets": retention_rate >= 0.75,
        },
        {
            "metric": "Average Weekly Use Proportion",
            "estimate": weekly_use_avg,
            "success_criterion": "≥ 0.50",
            "meets": weekly_use_avg >= 0.50,
        },
        {
            "metric": "Clinicians Meeting ≥50% Weekly Use",
            "estimate": weekly_use_threshold,
            "success_criterion": "≥ 0.50",
            "meets": weekly_use_threshold >= 0.50,
        },
        {
            "metric": "Average Sessions per Intervention Week",
            "estimate": engagement_freq,
            "success_criterion": "Descriptive",
            "meets": True,
        },
    ]
    return feasibility_rows


def summarize_acceptability(surveys: pd.DataFrame) -> pd.DataFrame:
    tam_cols = [
        "tam_perceived_usefulness",
        "tam_perceived_ease_of_use",
        "tam_attitude_toward_use",
        "tam_behavioral_intention",
    ]
    filtered = surveys[surveys["survey_completed"]].copy()
    tam_summary = (
        filtered.groupby("timepoint")[tam_cols]
        .agg(["mean", "std", "count"])
        .rename(columns={"mean": "Mean", "std": "SD", "count": "N"})
    )
    tam_summary.columns = ["_".join(col).strip() for col in tam_summary.columns.values]
    return tam_summary.reset_index()


def summarize_usability(surveys: pd.DataFrame) -> Dict[str, object]:
    post = surveys[
        (surveys["timepoint"] == "Post-Intervention") & surveys["survey_completed"] & surveys["system_usability_scale"].notna()
    ]["system_usability_scale"]
    follow = surveys[
        (surveys["timepoint"] == "Follow-Up") & surveys["survey_completed"] & surveys["system_usability_scale"].notna()
    ]["system_usability_scale"]

    def sus_stats(series: pd.Series) -> Dict[str, object]:
        if series.empty:
            return {"mean": np.nan, "sd": np.nan, "n": 0, "pct_above_68": np.nan}
        return {
            "mean": series.mean(),
            "sd": series.std(ddof=1),
            "n": int(series.count()),
            "pct_above_68": float((series >= 68).mean()),
        }

    return {"post": sus_stats(post), "follow": sus_stats(follow)}


def format_percentage(value: float) -> str:
    if np.isnan(value):
        return "NA"
    return f"{value * 100:.1f}%"


def build_report(
    feasibility_rows: List[Dict[str, object]],
    tam_summary: pd.DataFrame,
    usability_summary: Dict[str, object],
    metadata: Dict[str, object],
) -> str:
    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    header = [
        "# AMIE-PTSD Primary Outcomes Report",
        "",
        f"_Generated: {timestamp}_",
        "",
        "## Study Configuration",
        f"- Clinicians simulated: {metadata.get('n_clinicians', 'NA')}",
        f"- Sites: {metadata.get('n_sites', 'NA')}",
        f"- Target enrollment: {metadata.get('target_enrollment', 'NA')}",
        f"- Seed: {metadata.get('seed', 'NA')}",
        "",
        "## Feasibility Outcomes",
    ]

    feasibility_lines: List[str] = []
    for row in feasibility_rows:
        estimate = row["estimate"]
        formatted_estimate = "NA" if np.isnan(estimate) else f"{estimate:.3f}"
        status = "✅" if row["meets"] else "⚠️"
        feasibility_lines.append(
            f"- {status} **{row['metric']}**: {formatted_estimate} (criterion: {row['success_criterion']})"
        )

    acceptability_lines = ["", "## Acceptability (TAM Subscales)", ""]
    if tam_summary.empty:
        acceptability_lines.append("No completed TAM surveys available.")
    else:
        column_header = "| Timepoint | Usefulness Mean (SD) | Ease Mean (SD) | Attitude Mean (SD) | Intention Mean (SD) | N |"
        separator = "| --- | --- | --- | --- | --- | --- |"
        rows: List[str] = []
        for _, row in tam_summary.iterrows():
            usefulness = f"{row['tam_perceived_usefulness_Mean']:.2f} ({row['tam_perceived_usefulness_SD']:.2f})"
            ease = f"{row['tam_perceived_ease_of_use_Mean']:.2f} ({row['tam_perceived_ease_of_use_SD']:.2f})"
            attitude = f"{row['tam_attitude_toward_use_Mean']:.2f} ({row['tam_attitude_toward_use_SD']:.2f})"
            intention = f"{row['tam_behavioral_intention_Mean']:.2f} ({row['tam_behavioral_intention_SD']:.2f})"
            n = int(row["tam_perceived_usefulness_N"])
            rows.append(f"| {row['timepoint']} | {usefulness} | {ease} | {attitude} | {intention} | {n} |")
        acceptability_lines.extend([column_header, separator, *rows])

    usability_lines = ["", "## Usability (System Usability Scale)", ""]
    for label, stats in (("Post-Intervention", usability_summary["post"]), ("Follow-Up", usability_summary["follow"])):
        if stats["n"] == 0:
            usability_lines.append(f"- {label}: no SUS responses.")
        else:
            usability_lines.append(
                f"- {label}: mean {stats['mean']:.2f} (SD {stats['sd']:.2f}, N={stats['n']}), "
                f"{format_percentage(stats['pct_above_68'])} scoring ≥68."
            )

    return "\n".join(header + feasibility_lines + acceptability_lines + usability_lines) + "\n"


def write_markdown(output_path: Path, report: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")


def convert_markdown_to_html(markdown_text: str) -> str:
    if md_lib is not None:
        return md_lib.markdown(markdown_text, extensions=["tables", "fenced_code"])
    escaped = html.escape(markdown_text)
    return f"<html><body><pre>{escaped}</pre></body></html>"


def save_html(markdown_text: str, html_path: Path) -> None:
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_content = convert_markdown_to_html(markdown_text)
    html_path.write_text(html_content, encoding="utf-8")


def save_docx(markdown_text: str, docx_path: Path) -> Optional[str]:
    if Document is None:
        return "python-docx not installed; skipping DOCX export."

    doc = Document()
    lines = markdown_text.splitlines()
    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            doc.add_paragraph("")
            continue
        if stripped.startswith("### "):
            doc.add_heading(stripped[4:].strip(), level=3)
        elif stripped.startswith("## "):
            doc.add_heading(stripped[3:].strip(), level=2)
        elif stripped.startswith("# "):
            doc.add_heading(stripped[2:].strip(), level=1)
        elif stripped.startswith("- "):
            doc.add_paragraph(stripped[2:].strip(), style="List Bullet")
        elif stripped.startswith("| ") and stripped.endswith(" |"):
            doc.add_paragraph(stripped)
        else:
            doc.add_paragraph(raw_line)

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(docx_path)
    return None


def main() -> None:
    args = parse_args()
    data = load_data(args.data_dir)

    feasibility_rows = summarize_feasibility(data["roster"], data["engagement"], data["metadata"])
    tam_summary = summarize_acceptability(data["surveys"])
    usability_summary = summarize_usability(data["surveys"])

    report = build_report(feasibility_rows, tam_summary, usability_summary, data["metadata"])
    write_markdown(args.output, report)
    print(f"Primary outcomes report written to {args.output}")

    html_output = args.html_output or args.output.with_suffix(".html")
    save_html(report, html_output)
    print(f"HTML version written to {html_output}")

    docx_output = args.docx_output or args.output.with_suffix(".docx")
    docx_warning = save_docx(report, docx_output)
    if docx_warning:
        print(docx_warning)
    else:
        print(f"DOCX version written to {docx_output}")


if __name__ == "__main__":
    main()
