
"""Dual-Detector Reliability Triage Framework - Streamlit prototype."""

import streamlit as st
import pandas as pd

from src.reliability_triage import (
    RAW_DISAGREEMENT_THRESHOLD,
    assess_reliability,
    load_research_results,
)

st.set_page_config(
    page_title="Dual-Detector Reliability Triage",
    page_icon="🛡️",
    layout="wide",
)

st.title("Dual-Detector Reliability Triage Framework")
st.caption(
    "An evaluation and warning layer for identifying potentially "
    "unreliable AI-text detector predictions."
)

st.info(
    "This prototype evaluates detector scores. It does not independently "
    "determine authorship or guarantee prediction correctness."
)

tab_demo, tab_results, tab_findings = st.tabs(
    ["Passage Assessment", "Research Evaluation", "Research Findings"]
)

# ---------------------------------------------------------
# TAB 1: INTERACTIVE PASSAGE ASSESSMENT
# ---------------------------------------------------------

with tab_demo:
    st.subheader("Assess detector reliability")

    st.write(
        "Enter the AI probabilities produced by RADAR and Fast-DetectGPT. "
        "The framework compares their disagreement with the "
        "human-calibrated warning threshold."
    )

    passage = st.text_area(
        "Passage (optional demonstration text)",
        placeholder="Paste a passage here...",
        height=130,
    )

    col1, col2 = st.columns(2)

    with col1:
        radar_score = st.number_input(
            "RADAR AI probability",
            min_value=0.0,
            max_value=1.0,
            value=0.90,
            step=0.01,
            format="%.4f",
        )

    with col2:
        fast_score = st.number_input(
            "Fast-DetectGPT AI probability",
            min_value=0.0,
            max_value=1.0,
            value=0.10,
            step=0.01,
            format="%.4f",
        )

    st.caption(
        f"Experimental warning threshold: "
        f"{RAW_DISAGREEMENT_THRESHOLD:.6f}"
    )

    if st.button("Assess reliability", type="primary"):
        try:
            result = assess_reliability(radar_score, fast_score)

            st.divider()
            st.subheader("Assessment result")

            if result.warning:
                st.warning(result.status)
            else:
                st.success(result.status)

            metric1, metric2, metric3 = st.columns(3)

            metric1.metric(
                "Raw disagreement",
                f"{result.disagreement:.4f}",
            )
            metric2.metric(
                "Warning threshold",
                f"{result.threshold:.4f}",
            )
            metric3.metric(
                "Warning triggered",
                "Yes" if result.warning else "No",
            )

            st.write("**Detector predictions**")

            prediction_df = pd.DataFrame({
                "Detector": ["RADAR", "Fast-DetectGPT"],
                "AI probability": [
                    result.radar_score,
                    result.fastdetect_score,
                ],
                "Binary prediction": [
                    result.radar_prediction,
                    result.fastdetect_prediction,
                ],
            })

            st.dataframe(
                prediction_df,
                use_container_width=True,
                hide_index=True,
            )

            st.write("**Interpretation**")
            st.write(result.explanation)

            st.caption(
                "A warning indicates substantial disagreement, not proof "
                "that the passage is paraphrased or AI-generated. "
                "No warning does not establish that the detectors are correct."
            )

        except ValueError as error:
            st.error(str(error))


# ---------------------------------------------------------
# LOAD EXISTING MEMBER 2 RESULTS
# ---------------------------------------------------------

@st.cache_data
def get_results():
    return load_research_results()


try:
    results = get_results()
except Exception as error:
    results = None
    st.error(f"Could not load research results: {error}")


# ---------------------------------------------------------
# TAB 2: RESEARCH EVALUATION
# ---------------------------------------------------------

with tab_results:
    st.subheader("Held-out evaluation results")

    if results is not None:
        prediction = results["08_heldout_failure_prediction.csv"]
        warning = results["09_heldout_warning_results.csv"]
        confidence = results["13_confidence_intervals.csv"]

        raw_all = prediction[
            (prediction["dataset"] == "all_text")
            & (prediction["failure_target"] == "any_failure")
            & (prediction["warning_signal"] == "raw_disagreement")
        ]

        raw_para = prediction[
            (prediction["dataset"] == "paraphrased_ai")
            & (prediction["failure_target"] == "any_failure")
            & (prediction["warning_signal"] == "raw_disagreement")
        ]

        heldout_all = warning[
            (warning["dataset"] == "all_text")
            & (warning["warning_signal"] == "raw_disagreement")
        ]

        heldout_para = warning[
            (warning["dataset"] == "paraphrased_ai")
            & (warning["warning_signal"] == "raw_disagreement")
        ]

        if not raw_all.empty and not raw_para.empty and not heldout_all.empty:
            all_row = raw_all.iloc[0]
            para_row = raw_para.iloc[0]
            all_warning = heldout_all.iloc[0]
            para_warning = heldout_para.iloc[0]

            st.markdown("**Main research metrics**")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Overall failure AUROC",
                f"{all_row['auroc']:.4f}",
            )
            c2.metric(
                "Paraphrased failure AUROC",
                f"{para_row['auroc']:.4f}",
            )
            c3.metric(
                "Failure recall",
                f"{all_warning['failure_recall']:.1%}",
            )
            c4.metric(
                "Human warning rate",
                f"{all_warning['human_warning_rate']:.2%}",
            )

            c5, c6, c7 = st.columns(3)

            c5.metric(
                "Observed warning precision",
                f"{all_warning['warning_precision']:.1%}",
            )
            c6.metric(
                "Paraphrased failure recall",
                f"{para_warning['failure_recall']:.1%}",
            )
            c7.metric(
                "Warnings issued",
                int(all_warning["total_warnings"]),
            )

            st.caption(
                "Metrics are from Member 2's source-aware held-out "
                "evaluation, not recalculated on the full dataset."
            )

        st.divider()
        st.markdown("**Comparison of warning signals**")

        comparison = prediction[
            (prediction["dataset"] == "all_text")
            & (prediction["failure_target"] == "any_failure")
        ][["warning_signal", "auroc", "average_precision"]].copy()

        comparison = comparison.sort_values("auroc", ascending=False)

        st.bar_chart(
            comparison.set_index("warning_signal")["auroc"],
            y_label="AUROC",
        )

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True,
        )

        st.divider()
        st.markdown("**Warning effectiveness at calibrated thresholds**")

        warning_display = warning[
            (warning["warning_signal"] == "raw_disagreement")
        ][[
            "dataset",
            "threshold",
            "total_failures",
            "total_warnings",
            "failures_caught",
            "failures_missed",
            "failure_recall",
            "warning_precision",
            "human_warning_rate",
        ]].copy()

        st.dataframe(
            warning_display,
            use_container_width=True,
            hide_index=True,
        )

        st.divider()
        st.markdown("**Confidence intervals for failure AUROC**")

        ci_display = confidence[
            confidence["warning_signal"] == "raw_disagreement"
        ][[
            "dataset",
            "auroc",
            "ci_lower",
            "ci_upper",
            "bootstrap_samples",
        ]]

        st.dataframe(
            ci_display,
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.warning("Research evaluation files are not available.")


# ---------------------------------------------------------
# TAB 3: RESEARCH FINDINGS
# ---------------------------------------------------------

with tab_findings:
    st.subheader("What do the results tell us?")

    if results is not None:
        paraphrase = results["10_heldout_paraphrase_detection.csv"]
        transitions = results["11_heldout_detection_transitions.csv"]
        induced = results["12_heldout_induced_failures.csv"]
        features = results["14_feature_failure_associations.csv"]

        st.markdown("**1. Failure prediction is not paraphrase detection**")

        st.write(
            "Raw disagreement predicts detector failures well, but it "
            "does not reliably distinguish paraphrased AI from original AI."
        )

        raw_para_detection = paraphrase[
            paraphrase["warning_signal"] == "raw_disagreement"
        ]

        if not raw_para_detection.empty:
            row = raw_para_detection.iloc[0]
            st.metric(
                "Paraphrase discrimination AUROC",
                f"{row['auroc']:.4f}",
            )

            st.write(
                f"Original AI warning rate: "
                f"{row['original_ai_warning_rate']:.2%}"
            )
            st.write(
                f"Paraphrased AI warning rate: "
                f"{row['paraphrased_ai_warning_rate']:.2%}"
            )

        st.divider()
        st.markdown("**2. Detector-specific failure transitions**")
        st.dataframe(
            transitions,
            use_container_width=True,
            hide_index=True,
        )

        st.divider()
        st.markdown("**3. Induced failures after paraphrasing**")
        st.dataframe(
            induced[induced["warning_signal"] == "raw_disagreement"],
            use_container_width=True,
            hide_index=True,
        )

        st.divider()
        st.markdown("**4. Linguistic features associated with failures**")

        significant = features[
            (features["adjusted_p_value"] < 0.05)
        ].copy()

        significant = significant.sort_values(
            "absolute_effect",
            ascending=False,
        )

        if not significant.empty:
            st.write(
                "Features with adjusted p-values below 0.05 "
                "in the exploratory analysis:"
            )
            st.dataframe(
                significant[[
                    "detector",
                    "feature",
                    "effect_size",
                    "adjusted_p_value",
                ]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.write("No significant associations found.")

    else:
        st.warning("Research findings files are not available.")


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.divider()

st.caption(
    "Research prototype | RAID benchmark | RADAR + Fast-DetectGPT | "
    "Disagreement-based reliability assessment"
)
