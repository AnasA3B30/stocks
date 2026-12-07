"""Training, evaluation, and next-observation forecasting."""

import random
from typing import Type

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from stock_prediction.data import FEATURES, constrain_ohlcv, make_windows
from stock_prediction.models import StockRNN

ModelType = Type[StockRNN]


def fit_model(
    model: StockRNN,
    x_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
) -> StockRNN:
    """Fit a model to sequence/target pairs."""
    dataset = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.MSELoss()

    for _ in range(epochs):
        model.train()
        for sequences, targets in loader:
            sequences = sequences.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(sequences), targets)
            loss.backward()
            optimizer.step()
    return model


def predict(model: StockRNN, sequences: np.ndarray, device: torch.device) -> np.ndarray:
    """Run inference for a batch of sequences."""
    model.eval()
    with torch.no_grad():
        inputs = torch.from_numpy(sequences).to(device)
        return model(inputs).cpu().numpy()


def run_model(
    model_type: ModelType,
    data: pd.DataFrame,
    lookback: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    hidden_size: int,
    device: torch.device,
) -> tuple[dict[str, float], np.ndarray]:
    """Evaluate on a chronological holdout, then refit and forecast."""
    split_at = int(len(data) * 0.8)
    if split_at <= lookback or len(data) <= split_at:
        raise ValueError(
            f"Need more than {lookback + 1} observations to create "
            "chronological training and test windows."
        )

    values = data[FEATURES].to_numpy(dtype=np.float64)
    evaluation_scaler = MinMaxScaler()
    evaluation_scaler.fit(values[:split_at])
    scaled = evaluation_scaler.transform(values).astype(np.float32)
    x_train, y_train = make_windows(scaled, lookback, lookback, split_at)
    x_test, y_test = make_windows(scaled, lookback, split_at, len(data))

    evaluation_model = model_type(hidden_size=hidden_size)
    fit_model(
        evaluation_model,
        x_train,
        y_train,
        epochs,
        batch_size,
        learning_rate,
        device,
    )
    test_prediction = constrain_ohlcv(
        evaluation_scaler.inverse_transform(predict(evaluation_model, x_test, device))
    )
    actual = evaluation_scaler.inverse_transform(y_test)
    errors = mean_absolute_error(actual, test_prediction, multioutput="raw_values")
    metrics = dict(zip(FEATURES, errors.tolist()))

    full_scaler = MinMaxScaler()
    full_scaled = full_scaler.fit_transform(values).astype(np.float32)
    x_full, y_full = make_windows(full_scaled, lookback, lookback, len(data))

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    forecast_model = model_type(hidden_size=hidden_size)
    fit_model(
        forecast_model,
        x_full,
        y_full,
        epochs,
        batch_size,
        learning_rate,
        device,
    )
    latest_window = full_scaled[-lookback:][np.newaxis, :, :]
    forecast = constrain_ohlcv(
        full_scaler.inverse_transform(predict(forecast_model, latest_window, device))
    )[0]
    return metrics, forecast
