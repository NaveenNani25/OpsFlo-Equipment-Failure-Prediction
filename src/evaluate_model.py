
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def evaluate_models(models, X_test, y_test):
    """
    Evaluate trained classification models
    using standard classification metrics.
    """

    results = []

    for model_name, model in models.items():

        # Generate predictions
        y_pred = model.predict(X_test)

        # Calculate evaluation metrics
        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test, y_pred, zero_division=0
        )

        recall = recall_score(
            y_test, y_pred, zero_division=0
        )

        f1 = f1_score(
            y_test, y_pred, zero_division=0
        )

        # Display confusion matrix
        cm = confusion_matrix(y_test, y_pred)

        print(f"\n{'=' * 50}")
        print(f"Model: {model_name}")
        print(f"{'=' * 50}")

        print("\nClassification Report:")
        print(classification_report(
            y_test, y_pred, zero_division=0
        ))

        print("\nConfusion Matrix:")
        print(cm)

        # Store results
        results.append({
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1
        })

    # Create comparison DataFrame
    results_df = pd.DataFrame(results)

    print("\nModel Performance Comparison:")
    print(results_df.to_string(index=False))

    return results_df
