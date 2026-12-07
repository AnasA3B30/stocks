# Stock OHLCV forecasting

`stock_rnn.py` trains separate PyTorch LSTM and GRU models. Each model uses the
previous 60 daily observations by default to forecast the next observation's
Open, High, Low, Close, and Volume values. The code is split into small modules:

- `stock_rnn.py` handles command-line options and displays results.
- `stock_prediction/data.py` loads and prepares OHLCV data.
- `stock_prediction/models.py` defines the shared recurrent structure plus
  separate `LSTMModel` and `GRUModel` classes.
- `stock_prediction/training.py` trains, evaluates, and forecasts.
- `visualize_stock_data.py` saves charts of raw and model-prepared OHLCV data.

Generate visualizations for a ticker using recent Yahoo Finance data:

```powershell
python .\visualize_stock_data.py --ticker AMZN --period 5y
```

Or visualize a local CSV:

```powershell
python .\visualize_stock_data.py --ticker AMZN --csv ".\Stocks_Data\AMZN_2006-01-01_to_2018-01-01.csv"
```

Charts are saved inside a folder for the selected ticker, for example
`visualizations\AMZN`. Overview charts are in `before_processing` and
`after_processing`. Monthly charts are under
`monthly\before_processing\<year>` and `monthly\after_processing\<year>`, with
one chart per month. After-processing charts show MinMax scaling fitted only
on the training split, along with an example input window and its next-row
target. Add `--show` to open the overview charts interactively.

By default, the script downloads recent daily history from Yahoo Finance for
AAPL. Choose another symbol or change the history period:

```powershell
python stock_rnn.py --ticker MSFT --period 5y
```

Choose one model or train both (the default):

```powershell
python .\stock_rnn.py --ticker AMZN --model gru
python .\stock_rnn.py --ticker AMZN --model lstm
python .\stock_rnn.py --ticker AMZN --model both
```

Training uses the CPU by default. Pass `--device cuda` if a working CUDA-enabled
PyTorch installation is available.

The existing CSV files can also be used explicitly. For example:

```powershell
python stock_rnn.py --ticker AAPL --csv "Stocks_Data\AAPL_2006-01-01_to_2018-01-01.csv"
```

Install dependencies with `pip install -r requirements.txt`. Training reports
mean absolute error for a chronological 20% holdout, then refits each model on
all available observations to produce the next-observation forecast. The CSVs
in this workspace end in 2018; use the Yahoo Finance default to train on
recent data.

These are experimental statistical forecasts, not investment advice or
guaranteed future prices.
