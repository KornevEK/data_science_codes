import numpy as np
import pandas as pd


def load_data(path: str):
    '''
    Docstring for load_data
    
    :param path: Path to csv
    :type path: str
    :return: Joined dataframe and dict of dataframes for different symbols
    '''
    df = pd.read_csv(path, 
                     delimiter=";", skiprows=1, 
                     names=["ts", "symbol", "bid_price", "bid_qty", "ask_price", "ask_qty"]
                     )
    df['ts'] = pd.to_datetime(df['ts'])
    df = df[
        (df["bid_price"] > 0) &
        (df["ask_price"] > 0)
    ].drop_duplicates().copy()
    df['mid_price'] = (df['bid_price'] + df['ask_price']) / 2
    df = df.set_index('ts') # drop duplicates before setting index
    symbols = df['symbol'].unique()
    dfs = {}
    for symbol in symbols:
        dfs[symbol] = df[df['symbol'] == symbol][['bid_price', 'bid_qty', 'ask_price', 'ask_qty', 'mid_price']].copy()
        assert dfs[symbol].index.is_monotonic_increasing
    assert df.index.is_monotonic_increasing
    return df, dfs