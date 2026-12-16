| Experiment | Setting | Metric(s) | Value |
|---|---|---|---|
| Detector, test pairs | pHash threshold (baseline) | P / R / F1 / AP (%) | 99.6 / 65.1 / 78.7 / 70.7 |
| Detector, test pairs | Logistic regression | P / R / F1 / AP (%) | 85.6 / 81.0 / 83.2 / 91.2 |
| Split comparison | Linear SVM, random | Acc / macro-F1 (%) | 68.5 ± 1.4 / 68.4 ± 1.4 |
| Split comparison | Linear SVM, reference group | Acc / macro-F1 (%) | 32.1 ± 3.2 / 31.4 ± 3.0 |
| Split comparison | Linear SVM, auditor group | Acc / macro-F1 (%) | 54.9 ± 15.9 / 54.3 ± 14.2 |
| Split comparison | Random Forest, random | Acc / macro-F1 (%) | 82.6 ± 0.6 / 82.6 ± 0.5 |
| Split comparison | Random Forest, reference group | Acc / macro-F1 (%) | 41.5 ± 5.4 / 39.4 ± 5.0 |
| Split comparison | Random Forest, auditor group | Acc / macro-F1 (%) | 62.0 ± 21.3 / 61.3 ± 19.4 |
| Fixed test (600 frames) | Linear SVM, clean | Acc (%) | 31.4 ± 2.4 |
| Fixed test (600 frames) | Linear SVM, synthetic leak | Acc (%) | 88.9 ± 1.4 (+57.5 pp) |
| Fixed test (600 frames) | Linear SVM, burst leak | Acc (%) | 66.9 ± 6.4 (+35.6 pp) |
| Fixed test (600 frames) | Random Forest, clean | Acc (%) | 39.7 ± 4.2 |
| Fixed test (600 frames) | Random Forest, synthetic leak | Acc (%) | 97.8 ± 0.9 (+58.2 pp) |
| Fixed test (600 frames) | Random Forest, burst leak | Acc (%) | 80.7 ± 5.2 (+41.0 pp) |
