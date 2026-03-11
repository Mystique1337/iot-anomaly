"""
data_processor.py
IoT-ML-Cloud Framework — Layer 1: Data Ingestion & Preprocessing
Implements §3.3 of the methodology: column standardisation, shut-in handling,
interpolation/ARIMA imputation, and feature engineering.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")


COLUMN_MAP = {
    "DATE": "DATE",
    "GROSS (bbls/d)": "GROSS",
    "NET (bbls/d)": "NET",
    "WATER (bbls/d)": "WATER",
    "BS.W%": "BSW_PCT",
    "PRESSURE (psig)": "PRESSURE",
    "TEMP (°C)": "TEMP",
    "FLOW RATE (bbls/d)": "FLOW_RATE",
}


def load_all_channels(excel_path: str) -> dict[str, pd.DataFrame]:
    """Load all sheets from the NNPCL workbook and return cleaned DataFrames."""
    xls = pd.ExcelFile(excel_path)
    channels = {}
    for sheet in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet)
        df = _standardise_columns(df)
        df = _parse_dates(df)
        df = _handle_shutins(df)
        df = _impute_missing(df)
        df = _engineer_features(df)
        channels[sheet] = df
    return channels


def _standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """§3.3.1 — Standardise column names."""
    df = df.rename(columns={c: COLUMN_MAP.get(c, c) for c in df.columns})
    numeric_cols = ["GROSS", "NET", "WATER", "BSW_PCT", "PRESSURE", "TEMP", "FLOW_RATE"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """§3.3.1 — Parse DATE column and set as index."""
    df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")
    df = df.dropna(subset=["DATE"])
    df = df.sort_values("DATE").reset_index(drop=True)
    df = df.set_index("DATE")
    return df


def _handle_shutins(df: pd.DataFrame) -> pd.DataFrame:
    """§3.3.2 — Flag shut-in days vs active production."""
    prod_cols = ["GROSS", "NET", "WATER"]
    existing = [c for c in prod_cols if c in df.columns]
    df["ACTIVE"] = ~(df[existing].fillna(0).sum(axis=1) == 0)
    return df


def _impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """§3.3.3 — Linear interpolation for short gaps, forward fill for longer."""
    numeric_cols = ["GROSS", "NET", "WATER", "BSW_PCT", "PRESSURE", "TEMP", "FLOW_RATE"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].interpolate(method="linear", limit=7)
            df[col] = df[col].ffill().bfill()
    return df


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """§3.3.4 — Create rolling stats, lag features, anomaly flags."""
    # Only operate on active days for statistics
    for col in ["GROSS", "NET", "WATER", "PRESSURE"]:
        if col not in df.columns:
            continue
        df[f"{col}_MA7"] = df[col].rolling(7, min_periods=1).mean()
        df[f"{col}_MA30"] = df[col].rolling(30, min_periods=1).mean()
        df[f"{col}_STD7"] = df[col].rolling(7, min_periods=1).std().fillna(0)
        df[f"{col}_STD30"] = df[col].rolling(30, min_periods=1).std().fillna(0)
        # Lag features
        for lag in [1, 7, 30]:
            df[f"{col}_LAG{lag}"] = df[col].shift(lag)

    # BSW rate of change
    if "BSW_PCT" in df.columns:
        df["BSW_TREND"] = df["BSW_PCT"].diff().rolling(7, min_periods=1).mean().fillna(0)

    # Discrepancy Rate (Eq. 53)
    if "FLOW_RATE" in df.columns and "GROSS" in df.columns:
        df["DR"] = np.where(
            df["GROSS"] > 0,
            np.abs(df["GROSS"] - df["FLOW_RATE"]) / df["GROSS"] * 100,
            0,
        )
    else:
        df["DR"] = 0.0

    # Mass Balance Deviation (Eq. 55)
    if all(c in df.columns for c in ["GROSS", "NET", "WATER"]):
        df["MB_DEV"] = np.where(
            df["GROSS"] > 0,
            np.abs(df["GROSS"] - (df["NET"] + df["WATER"])) / df["GROSS"] * 100,
            0,
        )
    else:
        df["MB_DEV"] = 0.0

    # Anomaly indicator flags (§3.3.4)
    if "GROSS" in df.columns and "NET" in df.columns and "WATER" in df.columns:
        df["MASS_BALANCE_FLAG"] = (df["MB_DEV"] > 2).astype(int)

    if "BSW_PCT" in df.columns:
        df["SUDDEN_BSW_JUMP"] = (df["BSW_PCT"].diff().abs() > 10).astype(int)

    if "FLOW_RATE" in df.columns and "GROSS" in df.columns:
        df["FLOWRATE_FLAG"] = (df["DR"] > 5).astype(int)

    # Trust Index (Eq. 54)
    if "BSW_PCT" in df.columns and "GROSS" in df.columns:
        mape_30 = (
            np.abs(df["GROSS"] - df["GROSS_MA30"])
            / df["GROSS_MA30"].replace(0, np.nan)
            * 100
        )
        mape_30 = mape_30.fillna(0).clip(0, 100)
        pe = 1 - mape_30 / 100
        dr_norm = 1 - df["DR"].clip(0, 100) / 100
        bsw_norm = 1 - df["BSW_PCT"].clip(0, 100) / 100
        df["TRUST_INDEX"] = (dr_norm * pe * bsw_norm).clip(0, 1)

    df = df.fillna(0)
    return df


def get_active_data(df: pd.DataFrame) -> pd.DataFrame:
    """Return only active (producing) days."""
    return df[df["ACTIVE"]].copy()


def get_feature_matrix(df: pd.DataFrame, target: str = "NET") -> tuple:
    """Build X, y for ML models. Returns feature names too."""
    feature_cols = [
        "GROSS", "WATER", "BSW_PCT", "PRESSURE", "TEMP",
        "GROSS_MA7", "GROSS_MA30", "GROSS_STD7",
        "NET_MA7", "NET_MA30",
        "WATER_MA7", "PRESSURE_MA7",
        "GROSS_LAG1", "GROSS_LAG7",
        "NET_LAG1", "NET_LAG7",
        "BSW_TREND",
    ]
    available = [c for c in feature_cols if c in df.columns]
    active = get_active_data(df)
    X = active[available].values
    y = active[target].values if target in active.columns else None
    return X, y, available, active.index
