# Equipment Failure Prediction Using Machine Learning

## Project Overview

This project focuses on predicting machine failures using machine learning techniques based on industrial sensor measurements. The objective is to identify potential equipment failures in advance and support predictive maintenance.

The project uses the AI4I 2020 Predictive Maintenance Dataset and implements two classification algorithms: Logistic Regression and Random Forest.

## Objectives

- Predict whether industrial equipment will experience a failure.
- Perform data cleaning and preprocessing.
- Apply feature engineering to improve model representation.
- Train and compare Logistic Regression and Random Forest models.
- Evaluate model performance using standard classification metrics.
- Discuss model limitations and overfitting considerations.

## Dataset

**Dataset:** AI4I 2020 Predictive Maintenance Dataset

**Source:** UCI Machine Learning Repository

**Target variable:** `Machine failure`

- `0` – No machine failure
- `1` – Machine failure

The dataset contains equipment operating measurements, including air temperature, process temperature, rotational speed, torque, and tool wear.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook / Google Colab
- Git and GitHub

## Project Workflow

1. Data loading and exploration
2. Data preprocessing and cleaning
3. Removal of unnecessary identifiers and failure-mode columns to prevent target leakage
4. Feature engineering
5. Train-test splitting
6. Logistic Regression model training
7. Random Forest model training
8. Model evaluation and comparison
9. Performance analysis and limitations

## Feature Engineering

Two additional features are created:

**1. Temperature Difference**

Process temperature minus air temperature.

**2. Torque-Speed Interaction**

Torque multiplied by rotational speed.

These features represent additional relationships between equipment operating measurements.

## Machine Learning Models

### Logistic Regression
A baseline classification algorithm used to predict machine failure.

### Random Forest
An ensemble learning algorithm that combines multiple decision trees to perform classification.

## Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

The models are compared using the same test dataset.

## Repository Structure

```text
OpsFlo-Equipment-Failure-Prediction/
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── images/
│   └── results/
│
├── notebooks/
│   └── OpsFlo_Task3_Equipment_Failure_Prediction.ipynb
│
├── reports/
│
├── results/
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   └── evaluate_model.py
│
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/NaveenNani25/OpsFlo-Equipment-Failure-Prediction.git
```

Navigate to the project directory:

```bash
cd OpsFlo-Equipment-Failure-Prediction
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Execution

Open the notebook:

```text
notebooks/OpsFlo_Task3_Equipment_Failure_Prediction.ipynb
```

Run the notebook cells sequentially to perform data preprocessing, feature engineering, model training, and evaluation.

## Limitations

- The model performance depends on the quality and representativeness of the dataset.
- Machine failures are relatively rare, so accuracy alone may not reflect the model's effectiveness.
- Predictions based on historical sensor measurements may not capture every real-world equipment condition.
- Further validation using real industrial sensor data is required before deployment.

## Conclusion

This project demonstrates a traditional machine learning approach to equipment failure prediction. Logistic Regression and Random Forest are trained and evaluated to compare their classification performance. The project highlights the importance of data preprocessing, feature engineering, model evaluation, and leakage prevention in predictive maintenance.

## Author

**Machine Learning Project – OpsFlo AI Developer Intern Assignment, Task 3**
