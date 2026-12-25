

import pandas as pd


def create_features(df):
    """
    Create additional features from industrial sensor measurements.
    """

    df = df.copy()

    # Feature 1: Difference between process and air temperature
    df["Temperature difference [K]"] = (
        df["Process temperature [K]"]
        - df["Air temperature [K]"]
    )

    # Feature 2: Interaction between torque and rotational speed
    df["Torque-speed interaction"] = (
        df["Torque [Nm]"]
        * df["Rotational speed [rpm]"]
    )

    return df


