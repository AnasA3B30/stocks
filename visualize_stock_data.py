"""Save before- and after-processing charts for stock OHLCV data."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from stock_prediction.data import FEATURES, load_market_data


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot raw and model-prepared OHLCV data."
    )
    parser.add_argument("--ticker", default="AAPL", help="Ticker symbol (default: AAPL)")
    parser.add_argument("--period", default="5y", help="Yahoo Finance period (default: 5y)")
    parser.add_argument(
        "--csv",
        type=Path,
        help="Optional OHLCV CSV with Open, High, Low, Close, and Volume columns",
    )
    parser.add_argument("--lookback", type=positive_int, default=60)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("visualizations"),
        help="Folder for the before_processing and after_processing plots",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open the plots after saving them",
    )
    return parser.parse_args()


def plot_raw_data(
    data: pd.DataFrame,
    split_at: int,
    output_dir: Path,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    split_date = data.index[split_at]

    figure, (price_axis, volume_axis) = plt.subplots(
        2,
        1,
        figsize=(13, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    for feature in FEATURES[:4]:
        price_axis.plot(data.index, data[feature], label=feature, linewidth=1)
    price_axis.set_title("Raw OHLC prices")
    price_axis.set_ylabel("Price")
    price_axis.axvline(split_date, color="black", linestyle="--", label="Train/test split")
    price_axis.legend()

    volume_axis.plot(data.index, data["Volume"], color="tab:purple", linewidth=1)
    volume_axis.set_title("Raw trading volume")
    volume_axis.set_ylabel("Volume")
    volume_axis.set_xlabel("Date")
    volume_axis.axvline(split_date, color="black", linestyle="--")
    figure.tight_layout()
    timeseries_path = output_dir / "raw_ohlcv_timeseries.png"
    figure.savefig(timeseries_path, dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(2, 3, figsize=(13, 7))
    for axis, feature in zip(axes.flat, FEATURES):
        axis.hist(data[feature], bins=40, color="tab:blue", alpha=0.8)
        axis.set_title(feature)
        axis.set_ylabel("Observations")
    axes.flat[-1].set_visible(False)
    figure.suptitle("Raw feature distributions")
    figure.tight_layout()
    distribution_path = output_dir / "raw_feature_distributions.png"
    figure.savefig(distribution_path, dpi=150)
    plt.close(figure)

    return [timeseries_path, distribution_path]


def plot_processed_data(
    scaled: np.ndarray,
    dates: pd.Index,
    split_at: int,
    lookback: int,
    output_dir: Path,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    scaled_data = pd.DataFrame(scaled, index=dates, columns=FEATURES)
    split_date = dates[split_at]

    figure, axis = plt.subplots(figsize=(13, 6))
    for feature in FEATURES:
        axis.plot(scaled_data.index, scaled_data[feature], label=feature, linewidth=1)
    axis.axvline(split_date, color="black", linestyle="--", label="Train/test split")
    axis.set_title("Min-max scaled features (scaler fitted on training data)")
    axis.set_xlabel("Date")
    axis.set_ylabel("Scaled value")
    axis.legend(ncol=3)
    figure.tight_layout()
    timeseries_path = output_dir / "scaled_ohlcv_timeseries.png"
    figure.savefig(timeseries_path, dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(2, 3, figsize=(13, 7))
    for axis, feature in zip(axes.flat, FEATURES):
        axis.hist(scaled_data[feature], bins=40, color="tab:green", alpha=0.8)
        axis.set_title(feature)
        axis.set_ylabel("Observations")
    axes.flat[-1].set_visible(False)
    figure.suptitle("Scaled feature distributions")
    figure.tight_layout()
    distribution_path = output_dir / "scaled_feature_distributions.png"
    figure.savefig(distribution_path, dpi=150)
    plt.close(figure)

    window_start = split_at - lookback
    window_dates = dates[window_start:split_at]
    target_date = dates[split_at]
    figure, axes = plt.subplots(5, 1, figsize=(13, 12), sharex=True)
    for feature_index, (axis, feature) in enumerate(zip(axes, FEATURES)):
        axis.plot(
            window_dates,
            scaled[window_start:split_at, feature_index],
            label="Input window",
            color="tab:blue",
        )
        axis.scatter(
            [target_date],
            [scaled[split_at, feature_index]],
            label="Next-row target",
            color="tab:orange",
            zorder=3,
        )
        axis.set_ylabel(feature)
        axis.legend(loc="upper left")
    axes[-1].set_xlabel("Date")
    figure.suptitle(f"Example processed sequence: {lookback}-day input and next target")
    figure.tight_layout()
    window_path = output_dir / "example_processed_window.png"
    figure.savefig(window_path, dpi=150)
    plt.close(figure)

    return [timeseries_path, distribution_path, window_path]


def plot_monthly_data(
    data: pd.DataFrame,
    scaled: np.ndarray,
    ticker: str,
    output_dir: Path,
) -> int:
    """Save raw and scaled OHLCV plots, grouped into year/month folders."""
    scaled_data = pd.DataFrame(scaled, index=data.index, columns=FEATURES)
    raw_dir = output_dir / "before_processing"
    processed_dir = output_dir / "after_processing"
    plot_count = 0

    for month_start, raw_month in data.groupby(pd.Grouper(freq="MS")):
        if raw_month.empty:
            continue

        year = month_start.strftime("%Y")
        month_name = month_start.strftime("%Y-%m")
        scaled_month = scaled_data.loc[raw_month.index]

        raw_year_dir = raw_dir / year
        raw_year_dir.mkdir(parents=True, exist_ok=True)
        figure, (price_axis, volume_axis) = plt.subplots(
            2,
            1,
            figsize=(12, 7),
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1]},
        )
        for feature in FEATURES[:4]:
            price_axis.plot(raw_month.index, raw_month[feature], label=feature)
        price_axis.set_title(f"{ticker} raw OHLC prices — {month_name}")
        price_axis.set_ylabel("Price")
        price_axis.legend(ncol=4)
        volume_axis.plot(
            raw_month.index,
            raw_month["Volume"],
            color="tab:purple",
        )
        volume_axis.set_title("Raw trading volume")
        volume_axis.set_ylabel("Volume")
        volume_axis.set_xlabel("Date")
        figure.tight_layout()
        figure.savefig(raw_year_dir / f"{month_name}.png", dpi=120)
        plt.close(figure)

        processed_year_dir = processed_dir / year
        processed_year_dir.mkdir(parents=True, exist_ok=True)
        figure, axis = plt.subplots(figsize=(12, 6))
        for feature in FEATURES:
            axis.plot(scaled_month.index, scaled_month[feature], label=feature)
        axis.set_title(f"{ticker} scaled OHLCV — {month_name}")
        axis.set_xlabel("Date")
        axis.set_ylabel("Scaled value")
        axis.legend(ncol=3)
        figure.tight_layout()
        figure.savefig(processed_year_dir / f"{month_name}.png", dpi=120)
        plt.close(figure)
        plot_count += 1

    return plot_count


def main() -> None:
    args = parse_args()
    if args.csv is not None and not args.csv.is_file():
        raise SystemExit(f"CSV file not found: {args.csv}")

    data = load_market_data(args.ticker, args.period, args.csv)
    data.index = pd.to_datetime(data.index)
    split_at = int(len(data) * 0.8)
    if split_at <= args.lookback or len(data) <= split_at:
        raise SystemExit(
            f"Need enough observations for a training split and a "
            f"{args.lookback}-day input window."
        )

    scaler = MinMaxScaler()
    scaler.fit(data[FEATURES].to_numpy(dtype=np.float64)[:split_at])
    scaled = scaler.transform(data[FEATURES].to_numpy(dtype=np.float64))

    ticker_folder = "".join(
        character
        for character in args.ticker
        if character.isalnum() or character in "-_."
    ).strip("._-")
    if not ticker_folder:
        raise SystemExit("Ticker must contain at least one letter or number.")
    ticker_output_dir = args.output_dir / ticker_folder.upper()

    raw_files = plot_raw_data(
        data,
        split_at,
        ticker_output_dir / "before_processing",
    )
    processed_files = plot_processed_data(
        scaled,
        data.index,
        split_at,
        args.lookback,
        ticker_output_dir / "after_processing",
    )
    monthly_count = plot_monthly_data(
        data,
        scaled,
        ticker_folder.upper(),
        ticker_output_dir / "monthly",
    )

    print(f"Saved overview plots under: {ticker_output_dir}")
    for path in raw_files + processed_files:
        print(f"  {path}")
    print(
        f"Saved {monthly_count} raw and {monthly_count} scaled monthly plots "
        f"under: {ticker_output_dir / 'monthly'}"
    )

    if args.show:
        for path in raw_files + processed_files:
            image = plt.imread(path)
            plt.figure(figsize=(12, 7))
            plt.imshow(image)
            plt.axis("off")
            plt.show()
            plt.close()


if __name__ == "__main__":
    main()
