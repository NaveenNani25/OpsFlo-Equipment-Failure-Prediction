# Dataset

This project uses the **AI4I 2020 Predictive Maintenance Dataset** for equipment failure prediction.

## Dataset Source

- **Dataset:** AI4I 2020 Predictive Maintenance Dataset
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- **Task:** Binary classification
- **Target Variable:** `Machine failure`
- **Target Values:**
  - `0` – No machine failure
  - `1` – Machine failure

## Dataset Features

The dataset contains machine operating measurements, including:

- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear
- Machine type

## Data Directory Structure

```text
data/
├── raw/          # Original dataset
├── processed/    # Cleaned and processed dataset
├── images/       # Project visualizations
└── README.md     # Dataset documentation
```

## Data Preprocessing

The following preprocessing operations are performed:

1. Remove unnecessary columns such as `UDI` and `Product ID`.
2. Remove duplicate records.
3. Remove failure-mode indicators (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) to prevent target leakage.
4. Separate input features and target variable.
5. Apply feature engineering to create additional sensor-based features.

## Feature Engineering

Two additional features are created:

- **Temperature difference:** Process temperature minus air temperature.
- **Torque-speed interaction:** Torque multiplied by rotational speed.

**Note:** The original dataset is not included in this repository unless permitted by the dataset license and assignment requirements. Download it from the official source above.
