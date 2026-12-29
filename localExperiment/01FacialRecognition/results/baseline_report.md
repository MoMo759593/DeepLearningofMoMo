# Baseline Experiment Report

## 1. Experiment Configuration

- Model: Logistic Regression
- Features: F1, F2, F3, F4, F5
- Feature preprocessing: StandardScaler
- Training samples: 4000
- Testing samples: 1000
- Number of classes: 5

## 2. Overall Metrics

| Metric | Score |
|---|---:|
| Accuracy | 0.544 |
| Macro Precision | 0.522 |
| Macro Recall | 0.544 |
| Macro F1 | 0.524 |
| Weighted F1 | 0.524 |

## 3. Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Heart | 0.423 | 0.345 | 0.380 |
| Oblong | 0.687 | 0.835 | 0.754 |
| Oval | 0.418 | 0.255 | 0.317 |
| Round | 0.486 | 0.525 | 0.505 |
| Square | 0.594 | 0.760 | 0.667 |

## 4. Confusion Matrix

```text
[[ 69  33  38  38  22]
 [ 18 167   7   2   6]
 [ 58  35  51  37  19]
 [ 17   1  20 105  57]
 [  1   7   6  34 152]]
```

## 5. Preliminary Observations

- Oblong and Square have relatively high recognition rates.
- Heart and Oval are difficult to distinguish.
- Oval has the lowest Recall and F1-score.
- Five geometric width ratios provide some classification information, but their discriminative ability varies across classes.

## 6. Limitations

- Dataset identity overlap has not been audited.
- Feature definitions are geometric proxies, not standardized anthropometric measurements.
- Results describe this dataset split and do not establish real-world generalization.
