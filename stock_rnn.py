"""Command-line entry point for stock OHLCV forecasting."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from stock_prediction.data import FEATURES, load_market_data
from stock_prediction.models import GRUModel, LSTMModel
from stock_prediction.training import run_model


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train PyTorch LSTM and GRU models for next-observation OHLCV."
    )
    parser.add_argument("--ticker", default="AAPL", help="Yahoo Finance ticker (default: AAPL)")
    parser.add_argument(
        "--period",
        default="5y",
        help="Yahoo Finance daily history period, e.g. 1y or 5y (default: 5y)",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        help="Optional local OHLCV CSV with Open, High, Low, Close, Volume columns",
    )
    parser.add_argument("--lookback", type=positive_int, default=60)
    parser.add_argument("--epochs", type=positive_int, default=30)
    parser.add_argument("--batch-size", type=positive_int, default=64)
    parser.add_argument("--hidden-size", type=positive_int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--model",
        choices=("lstm", "gru", "both"),
        default="both",
        help="Model to train (default: both)",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Training device (default: cpu)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.learning_rate <= 0:
        raise SystemExit("--learning-rate must be positive")
    if args.csv is not None and not args.csv.is_file():
        raise SystemExit(f"CSV file not found: {args.csv}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested, but it is not available in this PyTorch environment.")

    device = torch.device(args.device)
    data = load_market_data(args.ticker, args.period, args.csv)
    source = "CSV" if args.csv else "Yahoo Finance"
    print(
        f"Loaded {len(data)} observations through {data.index[-1]} "
        f"for {args.ticker} ({source}); device: {device}"
    )

    forecasts: dict[str, np.ndarray] = {}
    available_models = {
        "lstm": ("LSTM", LSTMModel),
        "gru": ("GRU", GRUModel),
    }
    selected_models = (
        available_models.values()
        if args.model == "both"
        else (available_models[args.model],)
    )
    for label, model_type in selected_models:
        metrics, forecast = run_model(
            model_type=model_type,
            data=data,
            lookback=args.lookback,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            hidden_size=args.hidden_size,
            device=device,
        )
        forecasts[label] = forecast
        metric_text = ", ".join(
            f"{feature} MAE={metrics[feature]:.4f}" for feature in FEATURES
        )
        print(f"{label} chronological holdout: {metric_text}")

    forecast_table = pd.DataFrame.from_dict(
        forecasts,
        orient="index",
        columns=FEATURES,
    )
    forecast_table.index.name = "Model"
    print("\nNext-observation forecast (same units as the source data):")
    print(forecast_table.to_string(float_format=lambda value: f"{value:,.4f}"))


if __name__ == "__main__":
    main()
