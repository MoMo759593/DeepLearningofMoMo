# Permutation Importance Report

## Experiment Configuration

- Model: Logistic Regression
- Features: F1, F2, F3, F4, F5
- Evaluation Dataset: Testing Set (1000 samples)
- Scoring: Macro F1
- Repeats: 10
- Random State: 42

## Results

| Feature | Importance Mean | Importance Std |
|---|---:|---:|
| F4 | 0.2501 | 0.0106 |
| F3 | 0.2317 | 0.0154 |
| F2 | 0.1651 | 0.0156 |
| F1 | 0.1249 | 0.0081 |
| F5 | 0.0972 | 0.0093 |

## Observations

F4 has the highest permutation importance,
followed by F3 and F2.

F4 and F3 appear to be the most influential
features for the current trained model.

## Limitations

Permutation importance measures model dependence,
not causal contribution.

The five geometric features are highly correlated.
Independent permutation may create unrealistic
feature combinations and affect the interpretation.

Results are limited to the current dataset split
and Logistic Regression model.