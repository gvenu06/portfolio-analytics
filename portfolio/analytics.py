from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

TRADING_DAYS = 252


def log_returns(prices: np.ndarray) -> np.ndarray:
    prices = np.asarray(prices, dtype=np.float64)
    return np.diff(np.log(prices), axis=0)


def simple_returns(prices: np.ndarray) -> np.ndarray:
    prices = np.asarray(prices, dtype=np.float64)
    return prices[1:] / prices[:-1] - 1.0


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    c = np.cumsum(np.insert(np.asarray(x, dtype=np.float64), 0, 0.0))
    return (c[window:] - c[:-window]) / window


def rolling_std(x: np.ndarray, window: int, ddof: int = 1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = rolling_mean(x, window)
    m2 = rolling_mean(x * x, window)
    var = (m2 - m * m) * window / (window - ddof)
    return np.sqrt(np.clip(var, 0.0, None))


def rolling_volatility(returns: np.ndarray, window: int) -> np.ndarray:
    return rolling_std(returns, window) * np.sqrt(TRADING_DAYS)


def rolling_sharpe(returns: np.ndarray, window: int, risk_free_annual: float = 0.0) -> np.ndarray:
    excess = np.asarray(returns, dtype=np.float64) - risk_free_annual / TRADING_DAYS
    sd = rolling_std(excess, window)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = rolling_mean(excess, window) / sd * np.sqrt(TRADING_DAYS)
    return np.where(sd > 0, out, np.nan)


def rolling_beta(asset: np.ndarray, market: np.ndarray, window: int) -> np.ndarray:
    a = np.asarray(asset, dtype=np.float64)
    m = np.asarray(market, dtype=np.float64)
    ma, mm = rolling_mean(a, window), rolling_mean(m, window)
    cov = rolling_mean(a * m, window) - ma * mm
    var = rolling_mean(m * m, window) - mm * mm
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(var > 1e-18, cov / var, np.nan)


def drawdown(prices: np.ndarray) -> np.ndarray:
    p = np.asarray(prices, dtype=np.float64)
    return p / np.maximum.accumulate(p) - 1.0


def max_drawdown(prices: np.ndarray) -> float:
    return float(drawdown(prices).min()) if len(prices) else 0.0


def rolling_max_drawdown(prices: np.ndarray, window: int) -> np.ndarray:
    win = sliding_window_view(np.asarray(prices, dtype=np.float64), window)
    peaks = np.maximum.accumulate(win, axis=1)
    return (win / peaks - 1.0).min(axis=1)


@dataclass
class Summary:
    ticker: str
    observations: int
    total_return: float
    annual_return: float
    annual_volatility: float
    sharpe: float
    max_drawdown: float
    beta: float | None


def summarize(ticker: str, prices: np.ndarray, market: np.ndarray | None = None, risk_free_annual: float = 0.0) -> Summary:
    prices = np.asarray(prices, dtype=np.float64)
    r = simple_returns(prices)
    n = len(r)
    total = float(prices[-1] / prices[0] - 1.0) if len(prices) > 1 else 0.0
    ann_ret = float((1 + total) ** (TRADING_DAYS / n) - 1) if n else 0.0
    vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS)) if n > 1 else 0.0
    excess = r - risk_free_annual / TRADING_DAYS
    sd = excess.std(ddof=1) if n > 1 else 0.0
    sharpe = float(excess.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0
    beta = None
    if market is not None and len(market) == len(prices) and n > 1:
        mr = simple_returns(market)
        var = mr.var(ddof=1)
        beta = float(np.cov(r, mr, ddof=1)[0, 1] / var) if var > 0 else None
    return Summary(ticker, len(prices), total, ann_ret, vol, sharpe, max_drawdown(prices), beta)


def portfolio_returns(price_matrix: np.ndarray, weights: np.ndarray, rebalance_daily: bool = True) -> np.ndarray:
    P = np.asarray(price_matrix, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    R = P[1:] / P[:-1] - 1.0
    if rebalance_daily:
        return R @ w
    values = (P / P[0]) @ w
    return values[1:] / values[:-1] - 1.0


def correlation_matrix(price_matrix: np.ndarray) -> np.ndarray:
    return np.corrcoef(log_returns(price_matrix), rowvar=False)
