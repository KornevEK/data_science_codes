import numpy as np
import pandas as pd

from numba import jit, njit


@njit
def _compute(dt, price, prev_price, vol, mom, lam):
    '''
    Calculate momentum and volatility
    '''
    r = np.log(price / prev_price)

    var = vol * vol
    var = lam * var + (1 - lam) * (r * r / dt)
    mom = lam * mom + (1 - lam) * (r / dt)

    return np.sqrt(var), mom

class MicrostructureEstimator:
    '''
    Continously updates momentum and volatility and remembers state.
    If time gap is bigger than gap parameter, reset state.
    '''
    def __init__(self,
                 lam=0.95,
                 gap=1000):
        self.lam = lam
        self.gap_seconds = 1e-3 * gap # max gap in seconds
        
        self.prev_price = None
        self.prev_ts = None
        
        self.vol = 0.0
        self.mom = 0.0

    def update(self, timestamp, price):
        """
        timestamp
        price mid-price
        """

        if self.prev_price is None:
            self.prev_price = price
            self.prev_ts = timestamp
            return None, None

        dt = (timestamp - self.prev_ts).total_seconds()

        if dt <= 0 or dt > self.gap_seconds:
            # reset
            self.vol = 0.0
            self.mom = 0.0
            self.prev_price = price
            self.prev_ts = timestamp
            return None, None

        self.vol, self.mom = _compute(dt, price, self.prev_price, self.vol, self.mom, self.lam)

        self.prev_price = price
        self.prev_ts = timestamp

        return self.vol, self.mom