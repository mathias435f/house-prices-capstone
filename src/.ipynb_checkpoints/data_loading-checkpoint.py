import pandas as pd


def load_data(csv_path: str = "data/train.csv") -> pd.DataFrame:
    """
    Load the training data from the CSV file.

    Parameters
    ----------
    csv_path : str
        Path to the CSV file, relative to the project root.

    Returns
    -------
    pd.DataFrame
        Loaded dataset.
    """
    df = pd.read_csv(csv_path)
    return df
