
import pandas as pd
from pathlib import Path


def load_registers(data_dir="data"):

    data_dir = Path(data_dir)

    register_a = pd.read_csv(
        data_dir / "register_a.csv",
        dtype=str
    )

    register_b = pd.read_csv(
        data_dir / "register_b.csv",
        dtype=str
    )

    sample_key = pd.read_csv(
        data_dir / "sample_key.csv",
        dtype=str
    )

    return register_a, register_b, sample_key


def clean_dataframe(df):

    df = df.copy()

    # Remove unnecessary whitespace
    for column in df.columns:
        df[column] = df[column].str.strip()

    # Convert empty strings to missing values
    df = df.replace("", pd.NA)

    return df
