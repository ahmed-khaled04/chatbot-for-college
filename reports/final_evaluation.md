# Final subject-classifier evaluation

The frozen tfidf_svm classifier was evaluated on 19,861 held-out rows. The split and model selection precede these predictions.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Macro OvR AUC |
|---|---:|---:|---:|---:|---:|
| tfidf_nb | 0.9685 | 0.9618 | 0.9630 | 0.9623 | 0.9984 |
| tfidf_svm | 0.9826 | 0.9794 | 0.9788 | 0.9791 | 0.9991 |

## Errors and source style

| True subject | Precision | Recall | F1 | Most frequent wrong subject | Accuracy at ≤12 words | Accuracy at >12 words |
|---|---:|---:|---:|---|---:|---:|
| physics | 0.969 | 0.970 | 0.970 | chemistry (43 errors) | 1.000 (n=16) | 0.970 (n=2917) |
| chemistry | 0.970 | 0.957 | 0.964 | physics (63 errors) | 0.977 (n=86) | 0.956 (n=2757) |
| biology | 0.974 | 0.982 | 0.978 | chemistry (40 errors) | 0.928 (n=83) | 0.984 (n=2693) |
| math | 0.990 | 0.993 | 0.991 | cs (27 errors) | 1.000 (n=264) | 0.993 (n=6546) |
| cs | 0.994 | 0.992 | 0.993 | math (32 errors) | — (n=0) | 0.992 (n=4499) |

## Independent questions

The frozen classifier answered the routing task correctly on 32 of 50 original final questions. Each subject contributed ten. This small, assistant-authored sample is descriptive.
After the same forum greeting and sign-off were added to each question, 10 of 50 labels were correct and 27 predictions changed.

The historic 32-word cap was selected on the full corpus before the split. Source and subject are confounded for Computer Science. Length slices and the independent questions help characterize this risk. A larger student-authored set from additional sources would give a stronger external estimate.

The saved predictions contain one row per source record and one decision score per class. ROC uses each class’s own margin or probability. The classification report, confusion matrix, and error examples can be regenerated without fitting a model.
