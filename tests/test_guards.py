import numpy as np
import pandas as pd
import pytest

from revnews import study
from revnews.build import unsplit
from revnews.config import DATA

have = pytest.mark.skipif(not (DATA / "panel_dev.npz").exists(), reason="panel not built")


@have
def test_default_loader_has_no_holdout_dates():
    assert study.load_panel()["days"].max() <= pd.Timestamp("2020-12-31")


@have
def test_future_prices_and_filings_do_not_change_signal():
    p = study.load_panel()
    t = 1500
    adj, el = study.signal(p); g = study.groups(p)["news"]
    q = dict(p, px=p["px"].copy(), earn=p["earn"].copy(), other=p["other"].copy())
    q["px"][t + 1:] *= np.random.default_rng(0).uniform(.5, 2, q["px"][t + 1:].shape)
    q["earn"][t + 1:] = True
    adj2, _ = study.signal(q)
    np.testing.assert_array_equal(adj[:t + 1], adj2[:t + 1])
    np.testing.assert_array_equal(g[:t + 1], study.groups(q)["news"][:t + 1])


def test_unsplit_restores_quoted_price():
    p = pd.DataFrame({"ticker": "X", "close": [10., 10, 10], "stock_splits": [0, .1, 0], "source": "yahoo"})
    assert unsplit(p).tolist() == pytest.approx([1, 10, 10])
