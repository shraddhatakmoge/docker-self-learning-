import pandas as pd


def data_ingestion(data_path):
    """
    Reads the dataset and returns a DataFrame.
    """

    df = pd.read_csv(data_path,header=1)

    return df