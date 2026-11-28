
## Project Progress and Work Division

### Member 1 – Completed: Dataset, Detector Inference and Baseline Evaluation

Prepared and validated the RAID dataset containing **896 records**:

- 300 human-written passages
- 298 original AI passages
- 298 matched paraphrased AI passages

Implemented and evaluated both detectors using a 512-token input limit.

**Baseline Results**

| Metric | RADAR | Fast-DetectGPT |
|---|---:|---:|
| Accuracy | 67.52% | 87.17% |
| Precision | 97.21% | 94.13% |
| Recall | 52.68% | 86.07% |
| F1-score | 68.34% | 89.92% |
| AUROC | 0.8789 | 0.9323 |

**Paired Analysis**

- RADAR: 56 original-detected → paraphrased-missed cases.
- Fast-DetectGPT: 40 original-detected → paraphrased-missed cases.
- Combined detector predictions agree on 596 records and disagree on 300 records (33.48%).

**Completed Output Files** (`data/processed/`)

| File | Description |
|---|---|
| `radar_predictions.csv` | RADAR predictions and scores |
| `radar_paired_results.csv` | RADAR paired analysis |
| `fastdetect_predictions.csv` | Fast-DetectGPT predictions and scores |
| `fastdetect_paired_results.csv` | Fast-DetectGPT paired analysis |
| `detector_comparison_predictions.csv` | Combined detector predictions |
| `detector_baseline_comparison.csv` | Baseline metrics |
| `detector_comparison_paired_results.csv` | Combined paired results |

**Reproducibility Notebook:** `notebooks/Fast_DetectGPT_Inference.ipynb`

---

### Member 2 – Remaining Work: Disagreement Framework and Feature-Drift Analysis

1. **Score alignment and disagreement:** Examine both detector score distributions, calibrate/align their scores, and develop a normalized disagreement measure.
2. **Failure prediction:** Test whether disagreement identifies paraphrased AI passages that detectors misclassify as human.
3. **Warning threshold:** Establish a threshold using human calibration data and evaluate false alarms on separate held-out human passages.
4. **Feature drift:** Compare original and paraphrased AI text using perplexity, sentence length, burstiness, POS distributions, and semantic similarity.
5. **Final evaluation:** Analyze results and assess whether disagreement provides useful early-warning information.

**How to Start:** Pull the latest `main` branch from GitHub and load `detector_comparison_predictions.csv` and `detector_comparison_paired_results.csv` using pandas. Start by examining score distributions and planning score calibration before developing the disagreement metric.

---

**Project Status:** Dataset preparation, both detector inference pipelines, baseline evaluation, paired analysis, and combined prediction exports are complete. Member 2 is responsible for the remaining disagreement, failure-prediction, calibration, and feature-drift analysis.
