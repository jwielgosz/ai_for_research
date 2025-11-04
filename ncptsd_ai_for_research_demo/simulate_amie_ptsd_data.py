#!/usr/bin/env python3
"""
Simulate a multi-level dataset for the AMIE-PTSD hybrid effectiveness-implementation pilot.

The script produces several CSV files capturing clinician characteristics, weekly engagement,
surveys, patient outcomes, and implementation determinants aligned with the study description.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


# ------------------------------ Configuration ------------------------------ #

BASE_SITE_NAMES = [
    "Northeast VA Medical Center",
    "Midwest VA Medical Center",
    "Pacific VA Medical Center",
]

PROFESSIONS = [
    "Psychologist",
    "Clinical Social Worker",
    "Licensed Professional Counselor",
    "Nurse Practitioner",
]

PHASE_MAP = {
    1: "Baseline",
    2: "Baseline",
    3: "Baseline",
    4: "Baseline",
    5: "Intervention",
    6: "Intervention",
    7: "Intervention",
    8: "Intervention",
    9: "Intervention",
    10: "Intervention",
    11: "Intervention",
    12: "Intervention",
    13: "Follow-Up",
    14: "Follow-Up",
    15: "Follow-Up",
    16: "Follow-Up",
}

CFIR_CONSTRUCTS = [
    "Intervention Characteristics: Relative Advantage",
    "Intervention Characteristics: Adaptability",
    "Inner Setting: Implementation Climate",
    "Inner Setting: Leadership Engagement",
    "Characteristics of Individuals: Knowledge & Beliefs",
    "Process: Engaging Champions",
    "Outer Setting: Patient Needs & Resources",
]

QUAL_THEMES = [
    "Improved guidance for exposure therapy barriers",
    "Time savings for treatment planning",
    "Need for tighter EHR integration",
    "Concerns about over-reliance on AI",
    "Enhanced confidence managing comorbidities",
    "Desire for mobile app refinements",
]


# ----------------------------- Helper Dataclass ---------------------------- #

@dataclass(frozen=True)
class SimulationConfig:
    """Container for parameters governing the simulation."""

    n_clinicians: int
    n_sites: int
    patients_per_clinician: int
    target_enrollment: int
    seed: int
    output_dir: Path


# ----------------------------- Core Generators ----------------------------- #

def generate_site_names(n_sites: int) -> List[str]:
    if n_sites <= len(BASE_SITE_NAMES):
        return BASE_SITE_NAMES[:n_sites]
    extra = [f"VA Affiliate Site {idx}" for idx in range(1, n_sites - len(BASE_SITE_NAMES) + 1)]
    return BASE_SITE_NAMES + extra


def generate_clinician_roster(rng: np.random.Generator, config: SimulationConfig) -> pd.DataFrame:
    clinician_ids = [f"C{idx:03d}" for idx in range(1, config.n_clinicians + 1)]
    sites = generate_site_names(config.n_sites)
    site_choices = rng.choice(sites, size=config.n_clinicians, replace=True)

    profession_probs = np.array([0.4, 0.3, 0.2, 0.1])
    profession_choices = rng.choice(PROFESSIONS, size=config.n_clinicians, p=profession_probs)

    years_experience = np.clip(rng.normal(loc=6.5, scale=3.0, size=config.n_clinicians), 1, 25)
    ptsd_caseload = np.clip(rng.poisson(lam=18, size=config.n_clinicians), 6, 35)

    engagement_propensity = np.clip(rng.normal(loc=0.85, scale=0.12, size=config.n_clinicians), 0.55, 1.15)
    retention_prob = np.clip(0.72 + (engagement_propensity - 0.85) * 0.5, 0.55, 0.92)
    retained = rng.binomial(1, retention_prob).astype(bool)

    dropout_week = [
        None if keep else int(rng.integers(7, 16))
        for keep in retained
    ]

    roster = pd.DataFrame(
        {
            "clinician_id": clinician_ids,
            "site": site_choices,
            "profession": profession_choices,
            "years_experience": np.round(years_experience, 1),
            "ptsd_caseload": ptsd_caseload,
            "engagement_propensity": np.round(engagement_propensity, 3),
            "retained_end_of_trial": retained,
            "dropout_week": dropout_week,
        }
    )

    baseline_confidence = np.clip(
        rng.normal(loc=3.1, scale=0.5, size=config.n_clinicians) + (roster["engagement_propensity"] - 0.85) * 0.8,
        1.0,
        5.0,
    )
    roster["baseline_self_efficacy"] = np.round(baseline_confidence, 2)

    return roster


def generate_weekly_engagement(
    rng: np.random.Generator,
    roster: pd.DataFrame,
) -> pd.DataFrame:
    records: List[Dict[str, object]] = []

    for _, row in roster.iterrows():
        clinician_id = row["clinician_id"]
        propensity = row["engagement_propensity"]
        dropout_week: Optional[int] = row["dropout_week"]

        intervention_base = 2.5 + (propensity - 0.85) * 8
        follow_up_base = max(intervention_base * 0.6, 0.5)

        for week in range(1, 17):
            phase = PHASE_MAP[week]
            if dropout_week is not None and week >= dropout_week:
                sessions = 0
            else:
                if phase == "Baseline":
                    lam = max(propensity * 0.6, 0.4)
                elif phase == "Intervention":
                    lam = max(intervention_base, 0.6)
                else:
                    lam = max(follow_up_base, 0.3)
                sessions = int(rng.poisson(lam=lam))

            avg_duration = 0.0 if sessions == 0 else max(rng.normal(loc=7.5, scale=1.8), 3.0)
            unique_cases = 0 if sessions == 0 else int(np.clip(rng.normal(loc=1.6, scale=0.7), 1, sessions))
            issues_flagged = 0 if sessions == 0 else int(rng.binomial(n=sessions, p=0.12))

            records.append(
                {
                    "clinician_id": clinician_id,
                    "week": week,
                    "study_phase": phase,
                    "sessions_completed": sessions,
                    "avg_session_minutes": round(avg_duration, 2),
                    "unique_cases_discussed": unique_cases,
                    "issues_flagged_for_review": issues_flagged,
                }
            )

    engagement = pd.DataFrame.from_records(records)

    def weekly_use_rate(group: pd.DataFrame) -> float:
        intervention_weeks = group[group["study_phase"] == "Intervention"]
        if intervention_weeks.empty:
            return 0.0
        return float((intervention_weeks["sessions_completed"] > 0).mean())

    rates = engagement.groupby("clinician_id").apply(weekly_use_rate).rename("weekly_use_rate")
    return engagement.merge(rates, on="clinician_id", how="left")


def generate_surveys(
    rng: np.random.Generator,
    roster: pd.DataFrame,
) -> pd.DataFrame:
    timepoints = ["Baseline", "Post-Intervention", "Follow-Up"]
    survey_records: List[Dict[str, object]] = []

    for _, row in roster.iterrows():
        propensity = row["engagement_propensity"]
        dropout_week: Optional[int] = row["dropout_week"]

        tam_shift = (propensity - 0.85) * 1.5
        sus_base = 70 + tam_shift * 6

        for tp in timepoints:
            if tp == "Follow-Up" and dropout_week is not None and dropout_week < 13:
                completed = False
            elif tp == "Post-Intervention" and dropout_week is not None and dropout_week < 9:
                completed = False
            else:
                completed = True

            perceived_use = np.clip(rng.normal(loc=4.8 + tam_shift, scale=0.6), 1, 7)
            ease_of_use = np.clip(rng.normal(loc=5.2 + tam_shift * 0.8, scale=0.6), 1, 7)
            attitude = np.clip(rng.normal(loc=5.0 + tam_shift * 0.9, scale=0.7), 1, 7)
            behavioral_intent = np.clip(rng.normal(loc=5.1 + tam_shift, scale=0.6), 1, 7)
            confidence = np.clip(
                rng.normal(loc=3.2 + tam_shift * 0.8, scale=0.5) + (0.6 if tp != "Baseline" else 0.0),
                1,
                5,
            )
            fidelity = np.clip(
                rng.normal(loc=78 + tam_shift * 8 + (4 if tp != "Baseline" else 0), scale=6),
                55,
                98,
            )
            decision_time = np.clip(
                rng.normal(
                    loc=18 - 6 * (propensity - 0.75) - (3 if tp != "Baseline" else 0),
                    scale=2.5,
                ),
                8,
                30,
            )
            human_consults = max(
                0,
                int(
                    rng.poisson(
                        lam=max(2.8 - 1.4 * (propensity - 0.75) - (0.6 if tp != "Baseline" else 0), 0.2)
                    )
                ),
            )

            sus_score = np.nan
            if tp != "Baseline":
                sus_score = np.clip(rng.normal(loc=sus_base, scale=5.0), 55, 95)

            survey_records.append(
                {
                    "clinician_id": row["clinician_id"],
                    "timepoint": tp,
                    "tam_perceived_usefulness": round(perceived_use, 2),
                    "tam_perceived_ease_of_use": round(ease_of_use, 2),
                    "tam_attitude_toward_use": round(attitude, 2),
                    "tam_behavioral_intention": round(behavioral_intent, 2),
                    "system_usability_scale": round(sus_score, 2) if not np.isnan(sus_score) else np.nan,
                    "clinician_confidence": round(confidence, 2),
                    "treatment_fidelity_percent": round(fidelity, 1),
                    "avg_time_to_decision_minutes": round(decision_time, 2),
                    "human_consultations": human_consults,
                    "survey_completed": completed,
                }
            )

    return pd.DataFrame.from_records(survey_records)


def generate_patient_outcomes(
    rng: np.random.Generator,
    roster: pd.DataFrame,
    patients_per_clinician: int,
) -> pd.DataFrame:
    patient_records: List[Dict[str, object]] = []

    for _, row in roster.iterrows():
        clinician_id = row["clinician_id"]
        propensity = row["engagement_propensity"]
        retained = row["retained_end_of_trial"]

        n_patients = max(3, int(rng.poisson(lam=patients_per_clinician)))

        for patient_idx in range(1, n_patients + 1):
            patient_id = f"{clinician_id}-P{patient_idx:03d}"

            baseline_score = np.clip(rng.normal(loc=58, scale=9), 36, 80)
            retention_prob = np.clip(0.68 + (propensity - 0.8) * 0.35, 0.4, 0.9)
            retained_in_tx = rng.random() < retention_prob

            adequate_dose_prob = 0.45 + (propensity - 0.8) * 0.4
            adequate_dose = retained_in_tx and (rng.random() < np.clip(adequate_dose_prob, 0.2, 0.92))

            mean_change = -11 - 5 * (propensity - 0.8)
            change = rng.normal(loc=mean_change, scale=6.0)
            if not adequate_dose:
                change *= 0.6
            if not retained_in_tx:
                change *= 0.4

            follow_up_score = np.clip(baseline_score + change, 0, 80)
            pcl_reduction = baseline_score - follow_up_score
            clinical_response = pcl_reduction >= 10

            sessions_completed = int(np.clip(rng.normal(loc=adequate_dose_prob * 10 + 4, scale=2.5), 2, 16))
            time_to_first_decision = np.clip(
                rng.normal(loc=12 - 4 * (propensity - 0.8), scale=3.5),
                2,
                30,
            )

            patient_records.append(
                {
                    "clinician_id": clinician_id,
                    "patient_id": patient_id,
                    "baseline_pcl5": round(baseline_score, 1),
                    "followup_pcl5": round(follow_up_score, 1),
                    "pcl5_change": round(follow_up_score - baseline_score, 1),
                    "clinical_response": clinical_response,
                    "retained_in_treatment": retained_in_tx,
                    "adequate_dose_completed": adequate_dose,
                    "sessions_completed": sessions_completed,
                    "time_to_first_decision_days": round(time_to_first_decision, 1),
                    "clinician_retained": retained,
                }
            )

    return pd.DataFrame.from_records(patient_records)


def generate_cfir_assessments(
    rng: np.random.Generator,
    roster: pd.DataFrame,
) -> pd.DataFrame:
    cfir_records: List[Dict[str, object]] = []

    for _, row in roster.iterrows():
        clinician_id = row["clinician_id"]
        propensity = row["engagement_propensity"]
        dropout_week: Optional[int] = row["dropout_week"]

        for construct in CFIR_CONSTRUCTS:
            base_score = 3.6 + (propensity - 0.8) * 2.0
            adjustment = 0.0
            if "Leadership" in construct:
                adjustment -= 0.2
            if "Outer Setting" in construct:
                adjustment -= 0.1
            if dropout_week is not None and dropout_week < 12:
                adjustment -= 0.6

            rating = np.clip(rng.normal(loc=base_score + adjustment, scale=0.5), 1, 5)
            theme = rng.choice(QUAL_THEMES)

            cfir_records.append(
                {
                    "clinician_id": clinician_id,
                    "construct": construct,
                    "likert_rating": round(rating, 2),
                    "qualitative_theme": theme,
                }
            )

    return pd.DataFrame.from_records(cfir_records)


def generate_safety_reviews(
    rng: np.random.Generator,
    roster: pd.DataFrame,
) -> pd.DataFrame:
    months = ["Month 1", "Month 2", "Month 3", "Month 4"]
    review_records: List[Dict[str, object]] = []

    total_clinicians = len(roster)
    for month_idx, month in enumerate(months, start=1):
        review_records.append(
            {
                "review_month": month,
                "ai_recommendations_reviewed": int(rng.poisson(lam=total_clinicians * 4.5)),
                "escalations_to_human_expert": int(rng.poisson(lam=1.4)),
                "imminent_risk_flags": int(rng.binomial(n=2, p=0.35)),
                "actions_required": rng.choice(
                    ["Training Refresh", "No Action", "Guideline Clarification", "Policy Reminder"],
                    p=[0.2, 0.45, 0.2, 0.15],
                ),
            }
        )

    return pd.DataFrame.from_records(review_records)


# ----------------------------- Summary Metrics ----------------------------- #

def build_feasibility_table(
    roster: pd.DataFrame,
    engagement: pd.DataFrame,
    surveys: pd.DataFrame,
    config: SimulationConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    recruitment_rate = config.n_clinicians / config.target_enrollment

    retention_rate = roster["retained_end_of_trial"].mean()

    intervention_weeks = engagement[engagement["study_phase"] == "Intervention"]
    weekly_use_mean = intervention_weeks.groupby("clinician_id")["sessions_completed"].apply(lambda s: (s > 0).mean())
    weekly_use_avg = weekly_use_mean.mean()
    clinicians_meeting_threshold = (weekly_use_mean >= 0.5).mean()

    sus_scores = surveys[
        (surveys["timepoint"] == "Post-Intervention") & (surveys["survey_completed"])
    ]["system_usability_scale"].dropna()

    mean_sus = sus_scores.mean() if not sus_scores.empty else np.nan

    engagement_frequency = intervention_weeks["sessions_completed"].mean()

    feasibility = pd.DataFrame(
        [
            {
                "metric": "Recruitment Rate",
                "estimate": round(recruitment_rate, 3),
                "success_criterion": "≥ 0.80",
                "meets_criterion": recruitment_rate >= 0.80,
            },
            {
                "metric": "Retention Rate",
                "estimate": round(retention_rate, 3),
                "success_criterion": "≥ 0.75",
                "meets_criterion": retention_rate >= 0.75,
            },
            {
                "metric": "Weekly Use (Avg Proportion of Intervention Weeks with ≥1 Session)",
                "estimate": round(weekly_use_avg, 3),
                "success_criterion": "≥ 0.50",
                "meets_criterion": weekly_use_avg >= 0.50,
            },
            {
                "metric": "Clinicians Meeting Weekly Use Threshold",
                "estimate": round(clinicians_meeting_threshold, 3),
                "success_criterion": "≥ 0.50",
                "meets_criterion": clinicians_meeting_threshold >= 0.50,
            },
            {
                "metric": "System Usability Scale Mean",
                "estimate": round(mean_sus, 2) if not np.isnan(mean_sus) else np.nan,
                "success_criterion": "≥ 68",
                "meets_criterion": (mean_sus >= 68) if not np.isnan(mean_sus) else False,
            },
            {
                "metric": "Average Weekly Sessions During Intervention",
                "estimate": round(engagement_frequency, 2),
                "success_criterion": "Descriptive",
                "meets_criterion": True,
            },
        ]
    )

    return feasibility


def create_metadata(config: SimulationConfig) -> Dict[str, object]:
    return {
        "n_clinicians": config.n_clinicians,
        "n_sites": config.n_sites,
        "patients_per_clinician": config.patients_per_clinician,
        "target_enrollment": config.target_enrollment,
        "seed": config.seed,
    }


# ------------------------------ Script Runner ------------------------------ #

def parse_args() -> SimulationConfig:
    parser = argparse.ArgumentParser(
        description="Generate a simulated dataset for the AMIE-PTSD pilot trial."
    )
    parser.add_argument(
        "--n-clinicians",
        type=int,
        default=30,
        help="Number of enrolled clinicians to simulate (default: 30).",
    )
    parser.add_argument(
        "--n-sites",
        type=int,
        default=3,
        help="Number of VA medical centers represented (default: 3).",
    )
    parser.add_argument(
        "--patients-per-clinician",
        type=int,
        default=8,
        help="Approximate number of patients per clinician (lambda for Poisson draw, default: 8).",
    )
    parser.add_argument(
        "--target-enrollment",
        type=int,
        default=36,
        help="Targeted clinician enrollment used to compute recruitment rate (default: 36).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("simulated_data"),
        help="Directory where CSV outputs will be written (default: ./simulated_data).",
    )
    args = parser.parse_args()

    output_dir = args.output_dir.expanduser().resolve()
    return SimulationConfig(
        n_clinicians=args.n_clinicians,
        n_sites=args.n_sites,
        patients_per_clinician=args.patients_per_clinician,
        target_enrollment=args.target_enrollment,
        seed=args.seed,
        output_dir=output_dir,
    )


def main() -> None:
    config = parse_args()
    config.output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(config.seed)

    roster = generate_clinician_roster(rng, config)
    engagement = generate_weekly_engagement(rng, roster)
    surveys = generate_surveys(rng, roster)
    patient_outcomes = generate_patient_outcomes(rng, roster, config.patients_per_clinician)
    cfir = generate_cfir_assessments(rng, roster)
    safety = generate_safety_reviews(rng, roster)
    feasibility = build_feasibility_table(roster, engagement, surveys, config, rng)

    roster_path = config.output_dir / "clinician_roster.csv"
    engagement_path = config.output_dir / "weekly_engagement.csv"
    survey_path = config.output_dir / "survey_responses.csv"
    patient_path = config.output_dir / "patient_outcomes.csv"
    cfir_path = config.output_dir / "cfir_assessments.csv"
    safety_path = config.output_dir / "safety_reviews.csv"
    feasibility_path = config.output_dir / "feasibility_summary.csv"
    metadata_path = config.output_dir / "simulation_metadata.json"

    roster.to_csv(roster_path, index=False)
    engagement.to_csv(engagement_path, index=False)
    surveys.to_csv(survey_path, index=False)
    patient_outcomes.to_csv(patient_path, index=False)
    cfir.to_csv(cfir_path, index=False)
    safety.to_csv(safety_path, index=False)
    feasibility.to_csv(feasibility_path, index=False)

    metadata = create_metadata(config)
    metadata["output_files"] = {
        "clinician_roster": str(roster_path),
        "weekly_engagement": str(engagement_path),
        "survey_responses": str(survey_path),
        "patient_outcomes": str(patient_path),
        "cfir_assessments": str(cfir_path),
        "safety_reviews": str(safety_path),
        "feasibility_summary": str(feasibility_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))

    print(f"Simulated data written to {config.output_dir}")


if __name__ == "__main__":
    main()
