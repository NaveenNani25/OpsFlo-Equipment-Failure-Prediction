import pandas as pd


def preprocess_data(df):
    """
    Clean the equipment failure dataset
    and separate features from the target.
    """

    df = df.copy()

    # Remove unnecessary ID columns
    columns_to_drop = ["UDI", "Product ID"]

    df.drop(
        columns=columns_to_drop,
        errors="ignore",
        inplace=True
    )

    # Remove duplicate records
    df.drop_duplicates(inplace=True)

    # Separate input features and target
    X = df.drop(columns=["Machine failure"])
    y = df["Machine failure"]

    return X, y
