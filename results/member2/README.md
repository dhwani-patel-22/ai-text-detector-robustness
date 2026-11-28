# Member 2: Detector Disagreement Analysis

## Main objective

Evaluate whether disagreement between RADAR and
Fast-DetectGPT can serve as a warning signal for
unreliable predictions under adversarial paraphrasing.

## Dataset

- Total passages: 896
- Calibration passages: 260
- Evaluation passages: 636
- Matched AI pairs: 298
- Source-aware calibration and evaluation split

## Main held-out results

- General failure prediction AUROC: 0.930814
- Paraphrased AI failure prediction AUROC: 0.932848
- Raw disagreement threshold: approximately 0.689894
- Overall failure recall: 50.00%
- Observed warning precision: 100.00%
- Human warning rate: 2.97%
- Paraphrasing discrimination AUROC: 0.544586

## Main conclusion

Detector disagreement is more useful for identifying
unreliable predictions than detecting paraphrasing itself.

## Limitations

- Shared detector failures remain difficult to identify.
- Approximately half of all failures remain unflagged.
- Results are specific to the evaluated dataset and detectors.
- Feature drift requires access to the original passage
  and is used only for explanatory analysis.
- Observed warning precision does not guarantee future
  warning precision.