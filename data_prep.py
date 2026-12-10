"""
data_prep.py - load, validate, clean and transform the 100,000 UK Used Car Data Set.

Source: Desai, A. (2020) 100,000 UK Used Car Data Set. Kaggle.
https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes

Only the nine manufacturer files are used. cclass.csv, focus.csv and the two
"unclean" files are separate single-model scrapes without tax/mpg columns and are
excluded.

Row-removal rules here are deterministic error checks (no statistics learned from
the data), so they can safely run before the train/test split. Anything that IS
learned from the data (imputation medians, scaling, encoding) lives in
GroupMedianImputer / the model pipelines and is fitted on training folds only,
to avoid data leakage.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

MAKES = {
    "audi": "Audi", "bmw": "BMW", "ford": "Ford", "hyundi": "Hyundai",
    "merc": "Mercedes", "skoda": "Skoda", "toyota": "Toyota",
    "vauxhall": "Vauxhall", "vw": "Volkswagen",
}
DATA_YEAR = 2020  # listings were collected in 2020 (newest registration year)

NUMERIC = ["age", "mileage", "tax", "mpg", "engineSize"]
CATEGORICAL = ["brand", "model", "transmission", "fuelType"]


def load_raw(raw_dir) -> pd.DataFrame:
    """Read the nine manufacturer files and combine them, adding a brand column."""
    frames = []
    for stem, brand in MAKES.items():
        df = pd.read_csv(Path(raw_dir) / f"{stem}.csv")
        df = df.rename(columns={"tax(£)": "tax"})  # Hyundai file uses a different header
        df["brand"] = brand
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["model"] = df["model"].str.strip()  # model names carry a leading space
    return df


def clean(df: pd.DataFrame):
    """Apply rule-based cleaning. Returns (clean_df, log) where log records every step."""
    log = [("Raw listings (9 manufacturer files)", len(df), "")]
    df = df.copy()

    n = len(df)
    df = df.drop_duplicates()
    log.append(("Remove exact duplicate listings", len(df), n - len(df)))

    n = len(df)
    df = df[(df["year"] <= DATA_YEAR) & (df["year"] >= 1990)]
    log.append(("Remove impossible registration years (2060, 1970)", len(df), n - len(df)))

    n = len(df)
    mislabelled = (df["model"] == "A Class") & (df["engineSize"] >= 4.0)
    df = df[~mislabelled]
    log.append(("Remove mislabelled 'A Class' listings with 4.0L engines", len(df), n - len(df)))

    # Impossible values -> missing (imputed later inside the model pipeline)
    bad_engine = (df["engineSize"] == 0) & (df["fuelType"] != "Electric")
    df.loc[bad_engine, "engineSize"] = np.nan
    log.append(("Set engine size 0 (non-electric) to missing", len(df), f"{bad_engine.sum()} values"))

    bad_mpg = (df["mpg"] < 10) | ((df["mpg"] > 150) & df["fuelType"].isin(["Petrol", "Diesel"]))
    df.loc[bad_mpg, "mpg"] = np.nan
    log.append(("Set impossible mpg (<10, or >150 for petrol/diesel) to missing", len(df), f"{bad_mpg.sum()} values"))

    # Rare categories
    rare = df["fuelType"].eq("Electric").sum()
    df["fuelType"] = df["fuelType"].replace({"Electric": "Other"})
    log.append(("Group rare 'Electric' fuel type into 'Other'", len(df), f"{rare} values"))

    df = df.reset_index(drop=True)
    return df, pd.DataFrame(log, columns=["step", "rows_remaining", "rows_or_values_affected"])


def transform(df: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering that uses no statistics from the data (safe before splitting)."""
    df = df.copy()
    df["age"] = DATA_YEAR - df["year"]          # age is more interpretable than year
    df["log_price"] = np.log(df["price"])        # target: removes right skew
    df["brand_model"] = df["brand"] + " " + df["model"]  # grouping key for Scenario B
    return df


class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """Fill missing engineSize / mpg with the median for the same car model, falling back
    to the brand median and then the overall median. Medians are learned in fit(), i.e.
    from training data only - so an unseen model in Scenario B falls back to its brand."""

    def __init__(self, cols=("engineSize", "mpg")):
        self.cols = cols

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.model_med_ = {c: X.groupby(["brand", "model"])[c].median() for c in self.cols}
        self.brand_med_ = {c: X.groupby("brand")[c].median() for c in self.cols}
        self.global_med_ = {c: X[c].median() for c in self.cols}
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c in self.cols:
            idx = pd.MultiIndex.from_frame(X[["brand", "model"]])
            by_model = pd.Series(self.model_med_[c].reindex(idx).values, index=X.index)
            by_brand = X["brand"].map(self.brand_med_[c])
            X[c] = X[c].fillna(by_model).fillna(by_brand).fillna(self.global_med_[c])
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else self.feature_names_in_, dtype=object)


def build_dataset(raw_dir):
    raw = load_raw(raw_dir)
    df, log = clean(raw)
    return raw, transform(df), log


if __name__ == "__main__":
    import sys
    raw_dir = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
    raw, df, log = build_dataset(raw_dir)
    Path("outputs").mkdir(exist_ok=True)
    log.to_csv("outputs/cleaning_log.csv", index=False)
    print(log.to_string(index=False))
    print(f"\nFinal dataset: {len(df):,} rows, {df['brand_model'].nunique()} car models")
