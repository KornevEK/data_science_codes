# Statistical Arbitrage Strategy

This project implements a statistical arbitrage strategy using microstructure estimation for volatility and momentum. It is designed to trade pairs of assets based on their spread deviations.

## Features

- **Microstructure Estimation**: Uses `estimator.py` to calculate volatility and momentum.
- **Arbitrage Strategy**: `strategy.py` contains the core logic for entry and exit signals based on Z-score of the spread.
- **Data Preparation**: helper functions in `data_preparation.py` to load and clean data.

## Installation

1.  Clone the repository:
    ```bash
    git clone <repository_url>
    cd arbitrage
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

    Or install the package in editable mode:
    ```bash
    pip install -e .
    ```

## Usage

### Running the Strategy
You can run the strategy using the provided modules. Here is a basic example:

```python
import pandas as pd
from src.data_preparation import load_data
from src.strategy import trade_arbitrage

# Load your data
# df, dfs = load_data('path/to/your/data.csv')

# Run strategy
# results, z_hist = trade_arbitrage(df, dfs)
# print(results)
```

### Demos
Check the `demo/` directory for Jupyter notebooks demonstrating the strategy and estimator:
- `demo/strategy_demo.ipynb`
- `demo/estimator_demo.ipynb`

## Project Structure

- `src/`: Source code modules.
    - `strategy.py`: Core trading logic.
    - `estimator.py`: Microstructure estimator (volatility, momentum).
    - `data_preparation.py`: Data loading and processing utilites.
- `data/`: Data storage (place your `quotes.csv` here).
- `demo/`: Jupyter notebooks.

## TODO

- Read file as stream (for big files)
- Use microprice instead of mid price
