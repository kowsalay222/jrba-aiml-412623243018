
# Bug Fix Report – Malligai Fibernet

| # | Function | What goes wrong | Cause in code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | encode_labels() | Uppercase and space-padded Yes/No values cause KeyError. | Dictionary lookup used the original value without normalization. | Used strip() and lower() before dictionary lookup. | Wrote a test using "Yes", " no ", "YES" and "No". |
| 2 | split_and_scale() | Test data influences the scaling process. | Scaler was fitted on the entire dataset before splitting. | Split data first, fit scaler on training data, and transform test data. | Wrote a test checking that scaled training features have mean approximately zero. |
| 3 | apply_threshold() | Probability equal to the threshold is incorrectly classified as 0. | Used > instead of >=. | Changed the comparison to >=. | Wrote a test using probability exactly equal to the threshold. |
| 4 | confusion_counts() | False positives and false negatives are counted incorrectly. | FP and FN conditions were swapped. | Corrected the conditions for FP and FN. | Wrote a test with known actual and predicted labels and checked the expected counts. |
| 5 | precision_recall() | Function raises ZeroDivisionError when a denominator is zero. | Divided without checking whether the denominator was zero. | Return 0.0 when the corresponding denominator is zero. | Wrote a test with no predicted positive cases. |
| 6 | f1() | F1 score is calculated incorrectly. | Used arithmetic mean instead of harmonic mean. | Implemented the harmonic mean formula and handled the zero case. | Wrote a test comparing the calculated F1 score with the expected result. |
