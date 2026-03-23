# Arbitrage Strategy Documentation

## Overview

The Arbitrage Strategy calculates a Z-score based on the spread between two assets, normalized by their combined volatility. It enters trades when the Z-score exceeds a certain threshold (entry) and exits when it reverts to a lower threshold (exit).

## Components

### Microstructure Estimator (`estimator.py`)

This component estimates volatility (`vol`) and momentum (`mom`) for the assets.
- **Method**: Recursive estimator with a decay factor (`lam`).
- **Inputs**: Timestamp, Price.
- **Outputs**: Volatility, Momentum.

### Strategy Engine (`strategy.py`)

The core engine iterates through the tick data (`book`) to simulate the trading strategy.

#### Parameters
- `latency`: Simulated latency in milliseconds.
- `window_size`: Size of the history window used for Z-score distribution.

#### Logic
1.  **Update**: For each tick, update the microstructure estimator.
2.  **Signal Calculation**:
    - `Spread = PriceA - PriceB`
    - `Z = Spread / sqrt(VolA^2 + VolB^2)`
3.  **Entry Logic**:
    - If `Z > Entry_Threshold` and momentum confirms, Go Short Spread (Short A, Long B).
    - If `Z < -Entry_Threshold` and momentum confirms, Go Long Spread (Long A, Short B).
4.  **Exit Logic**:
    - If `Z` reverts to `Exit_Threshold` (e.g., closer to 0), close the position.
    - Stop entry/exit logic based on latency constraints.

## Data Preparation (`data_preparation.py`)

Handles loading `quotes.csv` and preparing the DataFrame for the strategy.
- Filters invalid quotes.
- Calculates mid-prices.
- Splits data by symbol.
