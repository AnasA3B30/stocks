"""PyTorch recurrent model definitions."""

from typing import Type

import torch
from torch import nn

from stock_prediction.data import FEATURES


class StockRNN(nn.Module):
    """Shared recurrent model structure for OHLCV prediction."""

    def __init__(
        self,
        cell_type: Type[nn.Module],
        input_size: int = len(FEATURES),
        hidden_size: int = 64,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.recurrent = cell_type(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0,
        )
        self.output = nn.Linear(hidden_size, input_size)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        recurrent_output, _ = self.recurrent(sequence)
        return self.output(recurrent_output[:, -1, :])


class LSTMModel(StockRNN):
    """LSTM model that predicts all five OHLCV values."""

    def __init__(
        self,
        input_size: int = len(FEATURES),
        hidden_size: int = 64,
        num_layers: int = 2,
    ) -> None:
        super().__init__(nn.LSTM, input_size, hidden_size, num_layers)


class GRUModel(StockRNN):
    """GRU model that predicts all five OHLCV values."""

    def __init__(
        self,
        input_size: int = len(FEATURES),
        hidden_size: int = 64,
        num_layers: int = 2,
    ) -> None:
        super().__init__(nn.GRU, input_size, hidden_size, num_layers)
