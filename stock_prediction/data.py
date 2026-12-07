"""Download, clean, and prepare daily OHLCV data."""

from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["Open", "High", "Low", "Close", "Volume"]


def load_market_data(ticker: str, period: str, csv_path: Path | None) -> pd.DataFrame:
    """Load OHLCV data from a CSV file or Yahoo Finance."""
    if csv_path is not None:
        frame = pd.read_csv(csv_path)
        if "Date" in frame.columns:
            frame = frame.set_index("Date")
    else:
        import yfinance as yf

        frame = yf.Ticker(ticker).history(
            period=period,
            interval="1d",
            auto_adjust=False,
        )
        if frame.empty:
            raise RuntimeError(
                f"Yahoo Finance returned no daily data for {ticker!r} "
                f"for period {period!r}."
            )

    columns = {str(column).strip().lower(): column for column in frame.columns}
    missing = [feature for feature in FEATURES if feature.lower() not in columns]
    if missing:
        raise ValueError(f"Data is missing required columns: {', '.join(missing)}")

    data = frame[[columns[feature.lower()] for feature in FEATURES]].copy()
    data.columns = FEATURES
    data = data.apply(pd.to_numeric, errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    data = data.loc[~data.index.duplicated(keep="last")].sort_index()
    if len(data) < 3:
        raise ValueError("At least three complete OHLCV observations are required.")
    return data


def make_windows(
    values: np.ndarray,
    lookback: int,
    first_target: int,
    end_target: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build input sequences and their next-row targets."""
    targets = range(max(lookback, first_target), end_target)
    if end_target <= lookback or first_target >= end_target:
        return (
            np.empty((0, lookback, values.shape[1]), dtype=np.float32),
            np.empty((0, values.shape[1]), dtype=np.float32),
        )

    inputs = np.stack([values[index - lookback : index] for index in targets])
    outputs = np.stack([values[index] for index in targets])
    return inputs.astype(np.float32), outputs.astype(np.float32)


def constrain_ohlcv(values: np.ndarray) -> np.ndarray:
    """Keep predictions within basic valid OHLC ranges and nonnegative volume."""
    constrained = values.copy()
    constrained[..., 0] = np.maximum(constrained[..., 0], 0.0)
    constrained[..., 3] = np.maximum(constrained[..., 3], 0.0)
    constrained[..., 1] = np.maximum.reduce(
        (constrained[..., 1], constrained[..., 0], constrained[..., 3])
    )
    constrained[..., 2] = np.maximum(
        np.minimum.reduce(
            (constrained[..., 2], constrained[..., 0], constrained[..., 3])
        ),
        0.0,
    )
    constrained[..., 4] = np.maximum(constrained[..., 4], 0.0)
    return constrained
