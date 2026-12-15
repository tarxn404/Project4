# Breast Cancer Prediction: Train and Compare Models

A beginner machine learning project that trains three classification models on the Breast Cancer dataset and compares their accuracy. It also shows how changing one parameter changes the result.

Project given as part of training at Creator Space Lab.

## Dataset
- Breast Cancer Wisconsin dataset (built into scikit-learn, no download needed)
- 569 records, 30 numeric features
- Target: 0 = malignant, 1 = benign

## Tools Used
- Python
- scikit-learn

## Models Compared
| Model | Settings |
|---|---|
| KNN | StandardScaler + `n_neighbors=5` |
| Decision Tree | `max_depth=3` |
| Random Forest | `n_estimators=100` |

## Steps
1. Load the dataset
2. Split into 80% training and 20% testing data
3. Train each model using `fit()`
4. Predict on test data using `predict()`
5. Evaluate using `accuracy_score()`
6. Experiment with `max_depth` and `n_neighbors`

## How to Run
```
pip install scikit-learn
python compare_models.py
```

## Results
| Model | Accuracy |
|---|---|
| KNN | 0.9561 |
| Decision Tree | 0.9386 |
| Random Forest | 0.9561 |

**Experiments**
- Decision Tree: best at `max_depth=3` (0.9386); accuracy drops at depth 10 because the tree overfits the training data.
- KNN: accuracy improved from 0.9386 (`k=1`) to 0.9737 (`k=15`).

## Notes
- KNN uses distance, so features are scaled with `StandardScaler` inside a pipeline.
- The test set has only 114 records, so small accuracy differences between models are not strong evidence that one is better.
- Accuracy alone is not enough for medical data. Missing a malignant case is costly, so precision and recall should be checked in future work.
