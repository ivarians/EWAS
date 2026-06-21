from pathlib import Path

import pandas as pd

from config.settings import DATA_DIR


class Database:
    def __init__(self):
        self.data_dir = DATA_DIR
        self.data_dir.mkdir(exist_ok=True)

    def save_dataframe(self, df: pd.DataFrame, name: str) -> Path:
        path = self.data_dir / f"{name}.parquet"
        df.to_parquet(path)
        return path

    def load_dataframe(self, name: str) -> pd.DataFrame:
        path = self.data_dir / f"{name}.parquet"
        if path.exists():
            return pd.read_parquet(path)
        return pd.DataFrame()
