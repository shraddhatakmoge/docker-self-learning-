def data_preprocessing(df):
    """
    Performs basic preprocessing.
    """

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Fill missing values
    df = df.fillna(df.median(numeric_only=True))

    return df