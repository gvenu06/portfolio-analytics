import numpy as np
import pytest

from portfolio import analytics as an


@pytest.fixture
def series():
    rng = np.random.default_rng(0)
    m = rng.normal(0.0005, 0.01, 400)
    a = 1.3 * m + rng.normal(0, 0.005, 400)
    return 100 * np.exp(np.cumsum(a)), 100 * np.exp(np.cumsum(m))


def test_rolling_mean_and_std_match_naive():
    x = np.random.default_rng(1).normal(size=200)
    w = 20
    naive_mean = np.array([x[i : i + w].mean() for i in range(len(x) - w + 1)])
    naive_std = np.array([x[i : i + w].std(ddof=1) for i in range(len(x) - w + 1)])
    assert np.allclose(an.rolling_mean(x, w), naive_mean)
    assert np.allclose(an.rolling_std(x, w), naive_std)


def test_rolling_beta_matches_naive(series):
    px, mkt = series
    r, mr = an.simple_returns(px), an.simple_returns(mkt)
    w = 63
    naive = [np.cov(r[i : i + w], mr[i : i + w], ddof=0)[0, 1] / mr[i : i + w].var() for i in range(len(r) - w + 1)]
    got = an.rolling_beta(r, mr, w)
    assert np.allclose(got, naive)
    assert 1.1 < np.nanmean(got) < 1.5


def test_rolling_sharpe_matches_naive(series):
    r = an.simple_returns(series[0])
    w = 30
    naive = [r[i : i + w].mean() / r[i : i + w].std(ddof=1) * np.sqrt(252) for i in range(len(r) - w + 1)]
    assert np.allclose(an.rolling_sharpe(r, w), naive)


def test_sharpe_flat_series_is_nan():
    assert np.isnan(an.rolling_sharpe(np.zeros(10), 5)).all()


def test_drawdown():
    p = np.array([100, 120, 90, 95, 130, 65])
    assert an.max_drawdown(p) == pytest.approx(-0.5)
    assert an.drawdown(p)[2] == pytest.approx(-0.25)
    assert an.max_drawdown(np.array([])) == 0.0


def test_rolling_max_drawdown_matches_naive(series):
    px = series[0]
    w = 50
    naive = [an.max_drawdown(px[i : i + w]) for i in range(len(px) - w + 1)]
    assert np.allclose(an.rolling_max_drawdown(px, w), naive)


def test_summary(series):
    px, mkt = series
    s = an.summarize("X", px, mkt)
    assert s.observations == 400
    assert s.total_return == pytest.approx(px[-1] / px[0] - 1)
    assert 1.1 < s.beta < 1.5
    assert s.max_drawdown <= 0
    flat = an.summarize("F", np.array([1.0, 1.0, 1.0]))
    assert flat.sharpe == 0.0 and flat.beta is None


def test_portfolio_returns_rebalanced_and_buy_hold():
    P = np.array([[100, 50], [110, 50], [121, 55]], dtype=float)
    daily = an.portfolio_returns(P, np.array([1, 1]))
    assert daily == pytest.approx([0.05, 0.10])
    bh = an.portfolio_returns(P, np.array([0.5, 0.5]), rebalance_daily=False)
    assert bh[0] == pytest.approx(0.05)


def test_correlation_matrix_shape(series):
    c = an.correlation_matrix(np.column_stack(series))
    assert c.shape == (2, 2) and c[0, 1] > 0.8
