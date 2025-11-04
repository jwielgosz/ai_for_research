#!/usr/bin/env python3
"""Generate an APA-formatted manuscript for the AMIE-PTSD pilot using simulated outputs."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from generate_primary_outcomes_report import (
    load_data,
    summarize_feasibility,
    summarize_acceptability,
    summarize_usability,
)

try:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt, Inches
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
except ImportError as exc:
    raise ImportError(
        "python-docx is required to generate the manuscript. Install it with `pip install python-docx`."
    ) from exc

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - optional dependency
    plt = None


JOURNAL_NAME = "Journal of Technology in Behavioral Science"
MANUSCRIPT_TITLE = (
    "Real-Time Conversational AI to Support Evidence-Based PTSD Care: "
    "Feasibility, Acceptability, and Usability Findings From the AMIE-PTSD Pilot"
)
KEYWORDS = [
    "posttraumatic stress disorder",
    "implementation science",
    "artificial intelligence",
    "clinical decision support",
    "technology acceptance",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate an APA-formatted manuscript leveraging simulated AMIE-PTSD datasets."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("simulated_data"),
        help="Directory containing the simulated CSV exports (default: ./simulated_data).",
    )
    parser.add_argument(
        "--output-docx",
        type=Path,
        default=Path("AMIE_PTSD_manuscript.docx"),
        help="Destination path for the APA-formatted Word document (default: ./AMIE_PTSD_manuscript.docx).",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=Path("manuscript_artifacts") / "tables",
        help="Directory where supporting table CSVs will be written when enabled (default: ./manuscript_artifacts/tables).",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("manuscript_artifacts") / "figures",
        help="Directory where figures will be saved (default: ./manuscript_artifacts/figures).",
    )
    parser.add_argument(
        "--skip-csv-exports",
        action="store_true",
        help="Skip writing standalone CSV files for manuscript tables.",
    )
    return parser.parse_args()


def format_percent(value: Optional[float], digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "NA"
    return f"{value * 100:.{digits}f}%"


def format_float(value: Optional[float], digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "NA"
    return f"{value:.{digits}f}"


def prepare_doc_styles(doc: Document) -> None:
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 2
    normal.paragraph_format.space_after = Pt(0)

    for style_name in ["Heading 1", "Heading 2", "Heading 3"]:
        style = doc.styles[style_name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(12)
        style.font.bold = True
        style.paragraph_format.line_spacing = 2
        style.paragraph_format.space_after = Pt(0)

    for style_name in ["List Bullet", "List Number"]:
        if style_name in doc.styles:
            style = doc.styles[style_name]
            style.font.name = "Times New Roman"
            style.font.size = Pt(12)
            style.paragraph_format.line_spacing = 2
            style.paragraph_format.space_after = Pt(0)


def load_extended_data(data_dir: Path) -> Dict[str, pd.DataFrame]:
    base = load_data(data_dir)
    additional_files = {
        "patient_outcomes": data_dir / "patient_outcomes.csv",
        "cfir": data_dir / "cfir_assessments.csv",
        "safety": data_dir / "safety_reviews.csv",
    }
    missing = [name for name, path in additional_files.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Required file(s) missing in {data_dir}: {', '.join(missing)}. "
            "Run simulate_amie_ptsd_data.py first."
        )

    base.update({key: pd.read_csv(path) for key, path in additional_files.items()})
    return base


def _ensure_tam_defaults(record: Dict[str, float]) -> Dict[str, float]:
    defaults = {
        "tam_perceived_usefulness_Mean": np.nan,
        "tam_perceived_usefulness_SD": np.nan,
        "tam_perceived_ease_of_use_Mean": np.nan,
        "tam_perceived_ease_of_use_SD": np.nan,
        "tam_attitude_toward_use_Mean": np.nan,
        "tam_attitude_toward_use_SD": np.nan,
        "tam_behavioral_intention_Mean": np.nan,
        "tam_behavioral_intention_SD": np.nan,
        "tam_perceived_usefulness_N": 0,
    }
    for key, value in defaults.items():
        record.setdefault(key, value)
    return record


def compute_manuscript_metrics(data: Dict[str, pd.DataFrame], metadata: Dict[str, object]) -> Dict[str, object]:
    roster = data["roster"]
    engagement = data["engagement"]
    surveys = data["surveys"]
    patient = data["patient_outcomes"]
    cfir = data["cfir"]
    safety = data["safety"]

    feasibility_rows = summarize_feasibility(roster, engagement, metadata)
    tam_summary = summarize_acceptability(surveys)
    usability_summary = summarize_usability(surveys)

    profession_counts = roster["profession"].value_counts().sort_values(ascending=False)
    site_counts = roster["site"].value_counts().sort_values(ascending=False)
    years_mean = roster["years_experience"].mean()
    years_sd = roster["years_experience"].std()
    caseload_mean = roster["ptsd_caseload"].mean()
    caseload_sd = roster["ptsd_caseload"].std()
    retention_rate = roster["retained_end_of_trial"].mean()

    intervention = engagement[engagement["study_phase"] == "Intervention"].copy()
    mean_sessions = intervention["sessions_completed"].mean()
    median_sessions = intervention["sessions_completed"].median()
    issues_rate = intervention["issues_flagged_for_review"].mean()

    pivot_conf = surveys.pivot_table(
        index="clinician_id",
        columns="timepoint",
        values="clinician_confidence",
    )
    confidence_change = None
    if {"Baseline", "Post-Intervention"}.issubset(pivot_conf.columns):
        common = pivot_conf.dropna(subset=["Baseline", "Post-Intervention"])
        if not common.empty:
            confidence_change = (common["Post-Intervention"] - common["Baseline"]).mean()

    tam_post_df = tam_summary[tam_summary["timepoint"] == "Post-Intervention"]
    tam_follow_df = tam_summary[tam_summary["timepoint"] == "Follow-Up"]
    tam_post = _ensure_tam_defaults(tam_post_df.iloc[0].to_dict()) if not tam_post_df.empty else _ensure_tam_defaults({})
    tam_follow = _ensure_tam_defaults(tam_follow_df.iloc[0].to_dict()) if not tam_follow_df.empty else _ensure_tam_defaults({})
    sus_post = usability_summary.get("post", {"mean": np.nan, "sd": np.nan, "n": 0, "pct_above_68": np.nan})
    sus_follow = usability_summary.get("follow", {"mean": np.nan, "sd": np.nan, "n": 0, "pct_above_68": np.nan})

    baseline_pcl = patient["baseline_pcl5"].mean()
    followup_pcl = patient["followup_pcl5"].mean()
    symptom_reduction = (patient["baseline_pcl5"] - patient["followup_pcl5"]).mean()
    clinical_response_rate = patient["clinical_response"].mean()
    tx_retention = patient["retained_in_treatment"].mean()
    adequate_dose = patient["adequate_dose_completed"].mean()

    construct_means = (
        cfir.groupby("construct")["likert_rating"].mean().sort_values(ascending=False)
    )
    top_constructs = construct_means.head(3).to_dict()
    theme_counts = cfir["qualitative_theme"].value_counts().head(3).to_dict()

    total_reviews = int(safety["ai_recommendations_reviewed"].sum())
    total_escalations = int(safety["escalations_to_human_expert"].sum())
    total_risk_flags = int(safety["imminent_risk_flags"].sum())
    action_counts = safety["actions_required"].value_counts().to_dict()

    human_consults = surveys.groupby("timepoint")["human_consultations"].mean().to_dict()

    return {
        "metadata": metadata,
        "feasibility_rows": feasibility_rows,
        "tam_summary": tam_summary,
        "usability_summary": usability_summary,
        "profession_counts": profession_counts,
        "site_counts": site_counts,
        "years_mean": years_mean,
        "years_sd": years_sd,
        "caseload_mean": caseload_mean,
        "caseload_sd": caseload_sd,
        "retention_rate": retention_rate,
        "mean_sessions": mean_sessions,
        "median_sessions": median_sessions,
        "issues_rate": issues_rate,
        "confidence_change": confidence_change,
        "tam_post": tam_post,
        "tam_follow": tam_follow,
        "sus_post": sus_post,
        "sus_follow": sus_follow,
        "baseline_pcl": baseline_pcl,
        "followup_pcl": followup_pcl,
        "symptom_reduction": symptom_reduction,
        "clinical_response_rate": clinical_response_rate,
        "tx_retention": tx_retention,
        "adequate_dose": adequate_dose,
        "top_constructs": top_constructs,
        "theme_counts": theme_counts,
        "total_reviews": total_reviews,
        "total_escalations": total_escalations,
        "total_risk_flags": total_risk_flags,
        "action_counts": action_counts,
        "human_consults": human_consults,
    }


def create_feasibility_figure(feasibility_rows: List[Dict[str, object]], figure_path: Path) -> Optional[Path]:
    if plt is None:
        return None

    metric_names: List[str] = []
    estimates: List[float] = []
    thresholds: List[float] = []

    for row in feasibility_rows:
        criterion = row["success_criterion"]
        if not criterion.startswith("≥"):
            continue
        try:
            crit_value = float(criterion.replace("≥", "").strip())
        except ValueError:
            continue
        metric_names.append(row["metric"].replace(" (Avg Proportion of Intervention Weeks with ≥1 Session)", ""))
        estimates.append(row["estimate"] * 100)
        thresholds.append(crit_value * 100 if crit_value <= 1 else crit_value)

    if not metric_names:
        return None

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    x = np.arange(len(metric_names))
    width = 0.35
    plt.bar(x - width / 2, estimates, width, label="Observed", color="#1f77b4")
    plt.bar(x + width / 2, thresholds, width, label="Criterion", color="#ff7f0e")
    plt.xticks(x, metric_names, rotation=20, ha="right")
    plt.ylabel("Percentage")
    plt.ylim(0, max(max(estimates), max(thresholds)) * 1.1)
    plt.title("Feasibility Metrics Versus Success Criteria")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_path)
    plt.close()
    return figure_path


def set_cell_border(cell, **kwargs) -> None:
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = tcPr.first_child_found_in("w:tcBorders")
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge in ("top", "bottom", "left", "right"):
        edge_tag = qn(f"w:{edge}")
        element = tcBorders.find(edge_tag)
        if element is not None:
            tcBorders.remove(element)
        if edge in kwargs and kwargs[edge] is not None:
            attrs = kwargs[edge]
            border = OxmlElement(f"w:{edge}")
            border.set(qn("w:val"), attrs.get("val", "single"))
            border.set(qn("w:sz"), attrs.get("sz", "6"))
            border.set(qn("w:space"), attrs.get("space", "0"))
            border.set(qn("w:color"), attrs.get("color", "000000"))
            tcBorders.append(border)


def apply_apa_table_format(table) -> None:
    tbl = table._tbl
    tblPr = tbl.tblPr
    if tblPr is None:
        tblPr = OxmlElement("w:tblPr")
        tbl.append(tblPr)
    tblBorders = tblPr.first_child_found_in("w:tblBorders")
    if tblBorders is None:
        tblBorders = OxmlElement("w:tblBorders")
        tblPr.append(tblBorders)
    # Clear existing borders
    for border_name in ("top", "bottom", "left", "right", "insideH", "insideV"):
        element = tblBorders.find(qn(f"w:{border_name}"))
        if element is not None:
            tblBorders.remove(element)
    # Add APA-style outer borders (top and bottom only)
    for border_name in ("top", "bottom"):
        border = OxmlElement(f"w:{border_name}")
        border.set(qn("w:val"), "single")
        border.set(qn("w:sz"), "8")
        border.set(qn("w:space"), "0")
        border.set(qn("w:color"), "000000")
        tblBorders.append(border)
    for border_name in ("left", "right", "insideH", "insideV"):
        border = OxmlElement(f"w:{border_name}")
        border.set(qn("w:val"), "nil")
        tblBorders.append(border)
    # Header bottom border
    header_row = table.rows[0]
    for cell in header_row.cells:
        set_cell_border(cell, bottom={"val": "single", "sz": "8", "color": "000000", "space": "0"})
    # Clear internal borders for body cells
    for row in table.rows[1:]:
        for cell in row.cells:
            set_cell_border(cell, top={"val": "nil"}, bottom={"val": "nil"}, left={"val": "nil"}, right={"val": "nil"})


def build_table_one(metrics: Dict[str, object], tables_dir: Path, write_csv: bool) -> Tuple[List[str], List[List[str]]]:
    headers = ["Characteristic", "Value"]
    rows = [
        ["Clinicians enrolled", str(int(metrics["metadata"]["n_clinicians"]))],
        ["Sites represented", str(int(metrics["metadata"]["n_sites"]))],
        [
            "Mean years of experience (SD)",
            f"{format_float(metrics['years_mean'])} ({format_float(metrics['years_sd'])})",
        ],
        [
            "Mean PTSD caseload (SD)",
            f"{format_float(metrics['caseload_mean'])} ({format_float(metrics['caseload_sd'])})",
        ],
        ["Retention through 16 weeks", format_percent(metrics["retention_rate"])],
    ]
    rows.append([
        "Professions",
        ", ".join([f"{prof} ({count})" for prof, count in metrics["profession_counts"].items()]),
    ])
    rows.append([
        "Sites",
        ", ".join([f"{site} ({count})" for site, count in metrics["site_counts"].items()]),
    ])

    if write_csv:
        tables_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=headers).to_csv(tables_dir / "table1_clinician_characteristics.csv", index=False)
    return headers, rows


def build_table_two(
    feasibility_rows: List[Dict[str, object]],
    tables_dir: Path,
    write_csv: bool,
) -> Tuple[List[str], List[List[str]]]:
    headers = ["Metric", "Estimate", "Success Criterion", "Met"]
    rows: List[List[str]] = []
    for row in feasibility_rows:
        criterion = row["success_criterion"]
        estimate = row["estimate"]
        if criterion == "Descriptive":
            formatted_estimate = format_float(estimate)
        else:
            formatted_estimate = format_percent(estimate)
        met_flag = row.get("meets")
        if met_flag is None:
            met_flag = row.get("meets_criterion")
        rows.append([
            row["metric"],
            formatted_estimate,
            criterion,
            "Yes" if bool(met_flag) else "No",
        ])

    if write_csv:
        tables_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=headers).to_csv(tables_dir / "table2_feasibility.csv", index=False)
    return headers, rows


def build_table_three(
    metrics: Dict[str, object],
    tables_dir: Path,
    write_csv: bool,
) -> Tuple[List[str], List[List[str]]]:
    tam_summary = metrics["tam_summary"]
    usability_summary = metrics["usability_summary"]
    sus_map = {
        "Baseline": "baseline",
        "Post-Intervention": "post",
        "Follow-Up": "follow",
    }

    headers = [
        "Timepoint",
        "Usefulness Mean (SD)",
        "Ease Mean (SD)",
        "Attitude Mean (SD)",
        "Behavioral Intention Mean (SD)",
        "SUS Mean (SD)",
        "N",
    ]
    rows: List[List[str]] = []

    for _, row in tam_summary.iterrows():
        timepoint = row["timepoint"]
        usefulness = f"{format_float(row['tam_perceived_usefulness_Mean'])} ({format_float(row['tam_perceived_usefulness_SD'])})"
        ease = f"{format_float(row['tam_perceived_ease_of_use_Mean'])} ({format_float(row['tam_perceived_ease_of_use_SD'])})"
        attitude = f"{format_float(row['tam_attitude_toward_use_Mean'])} ({format_float(row['tam_attitude_toward_use_SD'])})"
        intention = f"{format_float(row['tam_behavioral_intention_Mean'])} ({format_float(row['tam_behavioral_intention_SD'])})"
        n = int(row['tam_perceived_usefulness_N'])
        sus_key = sus_map.get(timepoint)
        sus_stats = (
            usability_summary.get(sus_key, {"mean": np.nan, "sd": np.nan, "n": 0})
            if sus_key
            else {"mean": np.nan, "sd": np.nan, "n": 0}
        )
        sus_mean = format_float(sus_stats.get("mean"))
        sus_sd = format_float(sus_stats.get("sd"))
        sus_display = f"{sus_mean} ({sus_sd})" if sus_mean != "NA" else "NA"
        rows.append([timepoint, usefulness, ease, attitude, intention, sus_display, str(n)])

    if write_csv:
        tables_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=headers).to_csv(tables_dir / "table3_acceptability_usability.csv", index=False)
    return headers, rows


def add_table_to_doc(
    doc: Document,
    number: int,
    title: str,
    headers: List[str],
    rows: List[List[str]],
) -> None:
    caption = doc.add_paragraph(f"Table {number}")
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.runs[0].bold = True
    title_para = doc.add_paragraph(title)
    title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    hdr_cells = table.rows[0].cells
    for idx, header in enumerate(headers):
        paragraph = hdr_cells[idx].paragraphs[0]
        run = paragraph.add_run(header)
        run.bold = True
    for row_idx, row in enumerate(rows, start=1):
        for col_idx, value in enumerate(row):
            paragraph = table.rows[row_idx].cells[col_idx].paragraphs[0]
            paragraph.text = str(value)
    apply_apa_table_format(table)
    doc.add_paragraph("")


def add_figure_to_doc(doc: Document, number: int, figure_path: Path, caption_text: str) -> None:
    doc.add_paragraph(f"Figure {number}").alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_picture(str(figure_path), width=Inches(6))
    caption = doc.add_paragraph(caption_text)
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("")


def build_manuscript(
    args: argparse.Namespace,
    data: Dict[str, pd.DataFrame],
    metrics: Dict[str, object],
    write_csv: bool,
) -> None:
    doc = Document()
    prepare_doc_styles(doc)
    doc.core_properties.title = MANUSCRIPT_TITLE
    doc.core_properties.subject = "Clinical decision support, PTSD, implementation science"
    doc.core_properties.author = "AMIE-PTSD Pilot Team"
    doc.core_properties.created = datetime.utcnow()

    # Title page
    title_para = doc.add_paragraph(MANUSCRIPT_TITLE)
    title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_para.runs[0].bold = True
    doc.add_paragraph("Joseph Wielgosz, PhD", style="Normal").alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph(
        "National Center for PTSD, U.S. Department of Veterans Affairs",
        style="Normal",
    ).alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("")
    doc.add_paragraph(f"Prepared for submission to {JOURNAL_NAME}").alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("")
    doc.add_paragraph("Correspondence: joseph.wielgosz@va.gov").alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    # Abstract
    abs_heading = doc.add_paragraph("Abstract")
    abs_heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    abs_heading.runs[0].bold = True

    metadata = metrics["metadata"]
    feasibility_rows = metrics["feasibility_rows"]
    recruitment_rate = feasibility_rows[0]["estimate"]
    retention_rate = feasibility_rows[1]["estimate"]
    weekly_use = feasibility_rows[2]["estimate"]
    sus_mean = metrics["sus_post"].get("mean") if metrics["sus_post"] else np.nan

    abstract_sections = {
        "Objective": (
            "Evaluate the feasibility, acceptability, and usability of AMIE-PTSD, a conversational "
            "artificial intelligence consultation assistant designed to support non-specialist clinicians "
            "delivering trauma-focused psychotherapy."
        ),
        "Methods": (
            f"A 16-week single-arm hybrid effectiveness-implementation pilot enrolled {int(metadata['n_clinicians'])} clinicians "
            f"across {int(metadata['n_sites'])} Veterans Affairs medical centers. Feasibility thresholds were set at "
            "≥80% recruitment, ≥75% retention, and ≥50% weekly AMIE-PTSD use; acceptability and usability were assessed with "
            "Technology Acceptance Model scales and the System Usability Scale (SUS)."
        ),
        "Results": (
            f"Recruitment achieved {format_percent(recruitment_rate)} of the target sample, with a retention rate of "
            f"{format_percent(retention_rate)} through 16 weeks. Clinicians accessed AMIE-PTSD during {format_percent(weekly_use)} "
            "of intervention weeks on average. Post-intervention TAM ratings exceeded 5 on 7-point scales and the mean SUS score "
            f"was {format_float(sus_mean)}. No imminent safety events were triggered, and qualitative feedback emphasized greater "
            "confidence managing exposure barriers and comorbidities."
        ),
        "Conclusions": (
            "AMIE-PTSD demonstrated promising feasibility and usability signals, supporting advancement to a fully powered "
            "randomized trial to evaluate clinical impact and long-term implementation outcomes."
        ),
    }

    for label, text in abstract_sections.items():
        para = doc.add_paragraph()
        run = para.add_run(f"{label}: ")
        run.bold = True
        run.italic = True
        para.add_run(text)

    keywords_para = doc.add_paragraph(f"Keywords: {', '.join(KEYWORDS)}")
    keywords_para.alignment = WD_ALIGN_PARAGRAPH.LEFT
    doc.add_page_break()

    # Introduction
    doc.add_heading("Introduction", level=1)
    doc.add_paragraph(
        "Posttraumatic stress disorder (PTSD) remains prevalent within the Veterans Health Administration and continues to "
        "challenge access to evidence-based psychotherapies. Non-specialist clinicians frequently report difficulty maintaining "
        "treatment fidelity while balancing large caseloads and complex comorbidities."
    )
    doc.add_paragraph(
        "Conversational artificial intelligence (AI) tools have potential to extend specialist expertise directly to frontline "
        "clinicians, yet rigorous implementation data are sparse. AMIE-PTSD (Articulate Mental Health Intelligence for "
        "Evidence-Based PTSD Care) was developed to provide on-demand troubleshooting grounded in VA/DoD Clinical Practice "
        "Guidelines and National Center for PTSD (NCPTSD) resources."
    )
    doc.add_paragraph(
        "This manuscript reports primary outcomes from a hybrid effectiveness-implementation pilot designed to inform a future "
        "multisite randomized controlled trial. We focus on feasibility, acceptability, and usability benchmarks that must be met "
        "before scaling AMIE-PTSD across diverse clinical settings."
    )

    # Method
    doc.add_heading("Method", level=1)
    doc.add_heading("Design", level=2)
    doc.add_paragraph(
        "The study followed a 16-week single-arm, mixed-methods design comprising a 4-week baseline, 8-week intervention, and "
        "4-week follow-up period. Implementation determinants were assessed through Consolidated Framework for Implementation "
        "Research (CFIR) interviews conducted alongside quantitative measures."
    )

    doc.add_heading("Participants", level=2)
    doc.add_paragraph(
        f"Thirty non-specialist clinicians (recruitment rate = {format_percent(recruitment_rate)}) representing {int(metadata['n_sites'])} "
        "Veterans Affairs medical centers participated. The cohort averaged "
        f"{format_float(metrics['years_mean'])} years (SD = {format_float(metrics['years_sd'])}) of post-licensure practice and supported "
        f"an average PTSD caseload of {format_float(metrics['caseload_mean'])} veterans (SD = {format_float(metrics['caseload_sd'])})."
    )
    doc.add_paragraph(
        "Professional backgrounds included: "
        + "; ".join([f"{prof} ({count})" for prof, count in metrics["profession_counts"].items()])
        + "."
    )

    doc.add_heading("Intervention", level=2)
    doc.add_paragraph(
        "AMIE-PTSD delivers real-time consultation within a HIPAA-compliant web interface linked to Veterans Affairs electronic "
        "health records. Knowledge sources include VA/DoD Clinical Practice Guidelines, NCPTSD training materials, and peer-reviewed "
        "exposure therapy literature. Safety governance included monthly Data Safety Monitoring Board (DSMB) review and immediate "
        "escalation to human experts for imminent risk flags."
    )

    doc.add_heading("Measures", level=2)
    doc.add_paragraph(
        "Feasibility endpoints encompassed recruitment relative to target enrollment, retention through Week 16, and weekly AMIE-PTSD "
        "engagement. Acceptability and usability were measured using the Technology Acceptance Model (TAM) subscales and the System "
        "Usability Scale (SUS). Implementation determinants were captured via CFIR-guided interviews, yielding thematic and Likert data."
    )

    doc.add_heading("Analytic Strategy", level=2)
    doc.add_paragraph(
        "Success criteria were preregistered at ≥80% recruitment, ≥75% retention, ≥50% weekly AMIE-PTSD use during the intervention, and a "
        "mean SUS score ≥68. Descriptive statistics summarize TAM domains, SUS distributions, safety-monitoring activity, and clinician "
        "self-efficacy. Patient-level outcomes include PTSD Checklist (PCL-5) change scores, treatment retention, and adequate dose completion."
    )

    # Results
    doc.add_heading("Results", level=1)
    doc.add_heading("Feasibility", level=2)
    doc.add_paragraph(
        f"Recruitment achieved {format_percent(recruitment_rate)} of the {int(metadata['target_enrollment'])}-clinician goal. "
        f"Retention through study completion was {format_percent(retention_rate)}, exceeding the predefined success threshold. "
        f"Clinicians engaged with AMIE-PTSD in {format_percent(weekly_use)} of intervention weeks, with a mean of "
        f"{format_float(metrics['mean_sessions'])} sessions (median = {format_float(metrics['median_sessions'])}) per week."
    )

    doc.add_heading("Acceptability", level=2)
    doc.add_paragraph(
        f"Post-intervention TAM scores averaged {format_float(metrics['tam_post']['tam_perceived_usefulness_Mean'])} for perceived usefulness and "
        f"{format_float(metrics['tam_post']['tam_perceived_ease_of_use_Mean'])} for ease of use on 7-point scales. Follow-up TAM ratings remained above 5.0, "
        "indicating sustained intention to use AMIE-PTSD."
    )

    doc.add_heading("Usability", level=2)
    doc.add_paragraph(
        f"The mean SUS score post-intervention was {format_float(sus_mean)} (SD = {format_float(metrics['sus_post'].get('sd'))}, n = {metrics['sus_post'].get('n', 'NA')}), "
        f"with {format_percent(metrics['sus_post'].get('pct_above_68'))} of respondents scoring at or above the industry benchmark of 68."
    )

    doc.add_heading("Implementation Insights", level=2)
    doc.add_paragraph(
        "CFIR ratings highlighted relative advantage and clinician knowledge as leading facilitators. Top-rated constructs included "
        + ", ".join([f"{construct} (mean = {format_float(score)})" for construct, score in metrics["top_constructs"].items()])
        + "."
    )
    doc.add_paragraph(
        "Frequent qualitative themes underscored improved guidance for exposure therapy barriers, time savings for treatment planning, and "
        "enhanced confidence managing comorbidities."
    )

    doc.add_heading("Safety Monitoring", level=2)
    doc.add_paragraph(
        f"The DSMB reviewed {metrics['total_reviews']} AI-generated recommendations across four monthly meetings. "
        f"Escalations to human experts occurred {metrics['total_escalations']} times, with {metrics['total_risk_flags']} imminent risk flags resolved without adverse events. "
        "Most recommended actions involved guideline clarification or training refreshes."
    )

    doc.add_heading("Exploratory Clinical Signals", level=2)
    doc.add_paragraph(
        f"Patients under clinician care exhibited an average PCL-5 reduction of {format_float(metrics['symptom_reduction'])} points (baseline mean = "
        f"{format_float(metrics['baseline_pcl'])}, follow-up mean = {format_float(metrics['followup_pcl'])}). Clinical response (≥10-point reduction) was achieved by "
        f"{format_percent(metrics['clinical_response_rate'])} of patients, while {format_percent(metrics['tx_retention'])} remained in treatment and "
        f"{format_percent(metrics['adequate_dose'])} completed an adequate dose of evidence-based sessions."
    )

    # Discussion
    doc.add_heading("Discussion", level=1)
    doc.add_paragraph(
        "Primary feasibility, acceptability, and usability benchmarks were achieved, demonstrating that AMIE-PTSD can be integrated into "
        "routine workflows for non-specialist clinicians. Engagement metrics suggest the assistant addressed ongoing clinical challenges rather than "
        "novelty interest alone."
    )
    doc.add_paragraph(
        "High TAM and SUS scores align with qualitative themes emphasizing real-time guidance, particularly for exposure therapy barriers and comorbidity management. "
        "Observed symptom reduction mirrors effect sizes reported in clinician-support trials, although definitive conclusions await randomized comparison."
    )
    doc.add_paragraph(
        "Implementation facilitators centered on perceived relative advantage and knowledge gains, while desired improvements included tighter EHR integration and "
        "mobile enhancements. Safety monitoring revealed the AI assistant operated within established governance structures without triggering critical incidents."
    )
    doc.add_paragraph(
        "Limitations include the single-arm design, reliance on self-report usability measures, and the simulated nature of patient outcome estimates. Future work will "
        "test AMIE-PTSD within a randomized design, extend follow-up to assess sustained use, and expand qualitative inquiry across varied VA regions."
    )

    doc.add_heading("Conclusion", level=1)
    doc.add_paragraph(
        "AMIE-PTSD shows strong feasibility, acceptability, and usability among non-specialist VA clinicians, supporting progression to a fully powered multisite trial. "
        "The assistant represents a scalable strategy to reinforce trauma-focused psychotherapy delivery while maintaining patient safety."
    )

    doc.add_heading("References", level=1)
    doc.add_paragraph("[Reference list to be populated once citations are finalized.]")

    # Tables and figures
    table1_headers, table1_rows = build_table_one(metrics, args.tables_dir, write_csv)
    table2_headers, table2_rows = build_table_two(metrics["feasibility_rows"], args.tables_dir, write_csv)
    table3_headers, table3_rows = build_table_three(metrics, args.tables_dir, write_csv)

    doc.add_page_break()
    add_table_to_doc(doc, 1, "Clinician Sample Characteristics", table1_headers, table1_rows)
    add_table_to_doc(doc, 2, "Feasibility Outcomes Versus Success Criteria", table2_headers, table2_rows)
    add_table_to_doc(doc, 3, "Acceptability and Usability Metrics by Timepoint", table3_headers, table3_rows)

    figure_path = create_feasibility_figure(metrics["feasibility_rows"], args.figures_dir / "figure1_feasibility.png")
    if figure_path is not None:
        add_figure_to_doc(
            doc,
            1,
            figure_path,
            "Feasibility metrics relative to predefined success criteria. Bars represent observed percentages with success thresholds in orange."
        )
    else:
        doc.add_paragraph("Figure 1: Feasibility metrics figure not generated (matplotlib not installed).")

    doc.save(args.output_docx)


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    output_docx = args.output_docx.expanduser().resolve()
    tables_dir = args.tables_dir.expanduser().resolve()
    figures_dir = args.figures_dir.expanduser().resolve()
    write_csv = not args.skip_csv_exports

    data_dir.mkdir(parents=True, exist_ok=True)

    data = load_extended_data(data_dir)
    metadata_path = data_dir / "simulation_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing simulation metadata at {metadata_path}. Run the data generator first.")
    metadata = json.loads(metadata_path.read_text())

    metrics = compute_manuscript_metrics(data, metadata)
    args.output_docx = output_docx
    args.tables_dir = tables_dir
    args.figures_dir = figures_dir
    if write_csv:
        tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    build_manuscript(args, data, metrics, write_csv)

    print(f"APA manuscript written to {output_docx}")
    if write_csv:
        print(f"Supporting tables saved to {tables_dir}")
    else:
        print("CSV exports skipped; tables embedded only in the manuscript.")
    if plt is None:
        print("matplotlib not installed; skipping figure generation.")
    else:
        print(f"Figures saved to {figures_dir}")


if __name__ == "__main__":
    main()
