import pandas as pd
from src.config import DATA_PATH

def load_data(sample_size=200000):
    """
    Loads only first N rows to avoid memory crash.
    Increase sample_size gradually.
    """

    print("Loading dataset sample...")

    df = pd.read_csv(DATA_PATH, nrows=sample_size)

    print("Loaded shape:", df.shape)
    print("Columns:", list(df.columns))

    return df
