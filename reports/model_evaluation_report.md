# Equipment Failure Prediction – Model Evaluation Report

## 1. Project Overview
This project predicts machine failures using machine learning classification algorithms. The objective is to identify potential equipment failures using operational sensor data.

## 2. Dataset
- Dataset: AI4I 2020 Predictive Maintenance Dataset
- Source: UCI Machine Learning Repository
- Target variable: Machine failure
- Problem type: Binary classification

## 3. Data Preprocessing
- Removed unnecessary identifier columns.
- Removed failure-mode indicator columns to prevent data leakage.
- Removed duplicate records.
- Separated input features and target variable.

## 4. Feature Engineering
Created two additional features:
- Temperature difference = Process temperature − Air temperature
- Torque-speed interaction = Torque × Rotational speed

## 5. Machine Learning Models
The following models were implemented:
1. Logistic Regression
2. Random Forest Classifier

## 6. Model Evaluation
The models were evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

**Note:** Add the actual evaluation metrics from `results/model_comparison.csv`. Do not enter estimated values.

## 7. Model Comparison
Compare Logistic Regression and Random Forest based on their actual evaluation metrics. Discuss their ability to identify machine failures, particularly recall and F1-score.

## 8. Limitations
- The dataset may not represent every real-world industrial environment.
- Machine failure events are relatively rare.
- Model performance may change with different machines and operating conditions.

## 9. Conclusion
This project demonstrates how traditional machine learning algorithms can be applied to predictive maintenance. The comparison helps identify a suitable model for predicting equipment failures.
