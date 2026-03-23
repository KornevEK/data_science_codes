import numpy as np
import pandas as pd

from tqdm import tqdm

from estimator import MicrostructureEstimator


def trade_arbitrage(book, symbols, latency=400, window_size=20_000):
    '''
    Function that realizes and backtests a (now) simple arbitrage strategy
    based on volatility and momentum which takes slippage into account.
    
    :param book: Joined datafame of price updates
    :param symbols: Symbol names list
    :param latency: Latency before putting an order
    :param window_size: How many steps to accumulate data
    '''
    estimators = {symbol: MicrostructureEstimator() for symbol in symbols}
    mids = {symbol: 0.0 for symbol in symbols}
    bids = {symbol: 0.0 for symbol in symbols}
    asks = {symbol: 0.0 for symbol in symbols}
    vols = {symbol: None for symbol in symbols}
    moms = {symbol: None for symbol in symbols}
    
    pos = 0 # +1 long A short B, -1 opposite
    entry_spread = 0
    pnl = 0.0
    
    trades = []
    
    ENTRY_z = 2.0
    EXIT_z = 0.5
    
    for ts, row in tqdm(book.iterrows(), total=len(book)):
        sym = row['symbol']
        mids[sym] = row['mid_price']
        bids[sym] = row['bid_price']
        asks[sym] = row['ask_price']
        
        spread = mids[symbols[0]] - mids[symbols[1]]
        z = spread / np.sqrt(vols[symbols[0]]**2 + vols[symbols[1]]**2)
        
        # Update vol and mom after z to prevent lookahead bias ?
        vol, mom = estimators[sym].update(ts, mids[sym])
        vols[sym] = vol
        moms[sym] = mom
        
        if any(vol is None for vol in vols.values()):
            continue
        
        # ---------------- Entry
        if pos == 0:
            if z > ENTRY_z and moms[symbols[0]] < 0 and moms[symbols[1]] > 0:
                pos = -1
                entry_spread = asks[symbols[0]] - bids[symbols[1]]
                ts_open = ts
            elif z < -ENTRY_z and moms[symbols[0]] > 0 and moms[symbols[1]] < 0:
                pos = +1
                entry_spread = bids[symbols[0]] - asks[symbols[1]]
                ts_open = ts
        # ---------------- Hold and Exit
        elif pos == +1:
            if z >= -ENTRY_z:
                pos = 0
                continue
            elif ((ts - ts_open).total_seconds()) < (1e-3 * latency):
                continue
            elif abs(z) < EXIT_z:
                exit_spread = bids[symbols[0]] - asks[symbols[1]]
                pnl += exit_spread - entry_spread
                trades.append(exit_spread - entry_spread)
                pos = 0
        elif pos == -1:
            if z <= ENTRY_z:
                pos = 0
                continue
            elif ((ts - ts_open).total_seconds()) < (1e-3 * latency):
                continue
            elif abs(z) < EXIT_z:
                exit_spread = asks[symbols[0]] - bids[symbols[1]]
                pnl += entry_spread - exit_spread
                trades.append(entry_spread - exit_spread)
                pos = 0
    # if open at the end -- forcefully close
    if pos == +1:
        exit_spread = bids[symbols[0]] - asks[symbols[1]]
        pnl += exit_spread - entry_spread
        trades.append(exit_spread - entry_spread)
        pos = 0
    elif pos == -1:
        exit_spread = asks[symbols[0]] - bids[symbols[1]]
        pnl += entry_spread - exit_spread
        trades.append(entry_spread - exit_spread)
        pos = 0
        
    return {
        "pnl": pnl,
        "trades_amount": len(trades),
        "avg_trade": np.mean(trades) if trades else 0,
        "winrate": np.mean(np.array(trades) > 0) if trades else 0,
        "trades": trades,
    }