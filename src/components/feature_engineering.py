def feature_engineering(df):
    """
    Separates features and target.
    """

    X = df.drop(columns=["MEDV"])

    y = df["MEDV"]

    return X, y