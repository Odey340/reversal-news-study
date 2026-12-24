import numpy as np
import pandas as pd
import pytest

from revnews import engine as E
from revnews.stats import nw, block_boot_ci
from revnews.timing import trading_day_index


def test_formation_return_and_missing_price():
    px = np.array([[100.], [101], [102], [110]])
    assert E.formation_return(px, 3)[3, 0] == pytest.approx(.10)
    px[1] = np.nan
    assert np.isnan(E.formation_return(px, 3)[3, 0])


def test_peer_mean_excludes_self():
    r = np.array([[.01, .03, .05, .10]])
    out = E.peer_adjust(r, np.ones((1, 4), bool), np.array([0, 0, 0, 1]))
    assert out[0, 0] == pytest.approx(.01 - .04)
    assert out[0, 3] == pytest.approx(.10 - .03)  # lone stock falls back to the market


def test_weights_split_and_thin_side():
    rank = np.array([[.05, .15, .5, .85, .95]])
    w = E.weights(rank, np.ones((1, 5), bool), min_names=2)
    np.testing.assert_allclose(w, [[-.5, -.5, 0, .5, .5]])
    assert not E.weights(rank, np.array([[1, 1, 1, 1, 0]], bool), min_names=2).any()


def test_entry_exit_timing_and_turnover():
    # signal at close 2, buy close 3, sell close 5: only the moves on days 4 and 5 count
    px = np.array([[10., 10], [10, 10], [20, 10], [40, 10], [44, 10], [48.4, 10], [96.8, 10]])
    w = np.zeros((7, 2)); w[2] = [1, -1]
    pnl, turn, _ = E.backtest(w, px, hold=2)
    np.testing.assert_allclose(pnl, [0, 0, 0, 0, .05, .055, 0], atol=1e-12)
    np.testing.assert_allclose(turn, [0, 0, 0, 1, 0, (1.21 + 1) / 2, 0], atol=1e-12)


def test_unchanged_position_costs_only_drift():
    px = np.full((30, 2), 10.)
    _, turn, _ = E.backtest(np.tile([1., -1.], (30, 1)), px)
    assert turn[1:6].sum() == pytest.approx(2) and turn[7:].sum() == pytest.approx(0)


def test_missing_price_carried():
    px = np.array([[10., 10], [10, 10], [10, 10], [5, 10], [np.nan, 10], [np.nan, 10]])
    w = np.zeros((6, 2)); w[1] = [1, -1]
    assert E.backtest(w, px, hold=3)[0].sum() == pytest.approx(-.5 / 3)


def test_no_look_ahead():
    rng = np.random.default_rng(0)
    px = 50 * np.exp(np.cumsum(rng.normal(0, .02, (60, 80)), 0))
    el = np.ones(px.shape, bool)
    sig = lambda p: E.ranks(-E.peer_adjust(E.formation_return(p, 5), el), el)
    changed = px.copy(); changed[41:] *= rng.uniform(.5, 2, changed[41:].shape)
    np.testing.assert_array_equal(sig(px)[:41], sig(changed)[:41])


def test_noise_earns_nothing_and_planted_signal_is_found():
    rng = np.random.default_rng(3)
    e = rng.normal(0, .02, (1500, 200))
    el = np.ones(e.shape, bool)
    def t_stat(r):
        px = 50 * np.cumprod(1 + r, 0)
        rk = E.ranks(-E.peer_adjust(E.formation_return(px, 5), el), el)
        return nw(E.backtest(E.weights(rk, el), px)[0][10:])[1]
    assert abs(t_stat(e)) < 3
    r = e.copy()
    for d in range(2, len(r)):
        r[d] -= .10 * r[d - 2]
    assert t_stat(r) > 5


def test_rolling_any_window():
    ev = np.zeros((8, 1), bool); ev[2] = True
    assert E.rolling_any(ev, 3)[:, 0].tolist() == [0, 0, 1, 1, 1, 0, 0, 0]


def test_filing_cutoffs():
    days = pd.to_datetime(["2015-11-25", "2015-11-27", "2015-11-30"])
    t = pd.to_datetime(["2015-11-25 16:00", "2015-11-25 16:01", "2015-11-27 12:59", "2015-11-27 13:30",
                        "2015-11-28 09:00"])
    assert trading_day_index(t, days).tolist() == [0, 1, 1, 2, 2]


def test_bootstrap_covers_mean():
    lo, hi = block_boot_ci(np.random.default_rng(1).normal(1, 1, 2000))
    assert lo < 1 < hi
