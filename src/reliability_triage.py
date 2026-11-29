
"""Core logic for the Dual-Detector Reliability Triage Framework."""

from dataclasses import dataclass

RAW_DISAGREEMENT_THRESHOLD = 0.689894


@dataclass
class TriageResult:
    radar_score: float
    fastdetect_score: float
    disagreement: float
    threshold: float
    warning: bool
    radar_prediction: str
    fastdetect_prediction: str
    status: str
    explanation: str


def validate_probability(value: float, name: str) -> float:
    """Validate that a detector score is a probability between 0 and 1."""
    value = float(value)

    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")

    return value


def assess_reliability(
    radar_score: float,
    fastdetect_score: float,
    threshold: float = RAW_DISAGREEMENT_THRESHOLD,
) -> TriageResult:
    """
    Assess detector reliability using absolute raw-score disagreement.

    A warning is raised only when disagreement is strictly greater
    than the experimentally selected threshold.
    """
    radar_score = validate_probability(radar_score, "RADAR score")
    fastdetect_score = validate_probability(
        fastdetect_score, "Fast-DetectGPT score"
    )

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")

    disagreement = abs(radar_score - fastdetect_score)
    warning = disagreement > threshold

    radar_prediction = "AI-generated" if radar_score >= 0.5 else "Human"
    fastdetect_prediction = (
        "AI-generated" if fastdetect_score >= 0.5 else "Human"
    )

    if warning:
        status = "REVIEW RECOMMENDED"
        explanation = (
            "The two detectors show substantial disagreement. "
            "Their predictions may be unreliable; human review is recommended."
        )
    else:
        status = "NO DISAGREEMENT WARNING"
        explanation = (
            "The disagreement is below the selected threshold. "
            "This does not guarantee that either detector is correct."
        )

    return TriageResult(
        radar_score=radar_score,
        fastdetect_score=fastdetect_score,
        disagreement=disagreement,
        threshold=threshold,
        warning=warning,
        radar_prediction=radar_prediction,
        fastdetect_prediction=fastdetect_prediction,
        status=status,
        explanation=explanation,
    )


def load_research_results(results_dir="results/member2"):
    """Load the existing research evaluation outputs."""
    from pathlib import Path
    import pandas as pd

    results_dir = Path(results_dir)

    required_files = [
        "08_heldout_failure_prediction.csv",
        "09_heldout_warning_results.csv",
        "10_heldout_paraphrase_detection.csv",
        "11_heldout_detection_transitions.csv",
        "12_heldout_induced_failures.csv",
        "13_confidence_intervals.csv",
        "14_feature_failure_associations.csv",
    ]

    loaded = {}

    for filename in required_files:
        path = results_dir / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Required research result not found: {path}"
            )

        loaded[filename] = pd.read_csv(path)

    return loaded
