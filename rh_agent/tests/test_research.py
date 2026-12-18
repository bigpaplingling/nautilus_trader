import pytest

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")

from rh_agent.research.engine import perf, simulate, walk_forward  # noqa: E402
from rh_agent.research.strategies import exposure_to_weights, turn_of_month  # noqa: E402


def _frame():
    idx = pd.bdate_range("2020-01-01", periods=6)
    R = pd.DataFrame({"A": [0.0, 0.10, -0.05, 0.02, 0.0, 0.01]}, index=idx)
    rf = pd.Series(0.0, index=idx)
    return idx, R, rf


def test_lag_one_skips_the_trade_day():
    idx, R, rf = _frame()
    w = pd.DataFrame({"A": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}, index=idx)
    ret = simulate(w, R, rf, cost_bps=0.0, lag=1)
    # decided at close 0, traded at close 1, first return earned is day 2
    assert ret.iloc[:2].abs().sum() == 0
    assert ret.iloc[2] == pytest.approx(-0.05)


def test_lag_zero_earns_next_day():
    idx, R, rf = _frame()
    w = pd.DataFrame({"A": [1.0] * 6}, index=idx)
    ret = simulate(w, R, rf, cost_bps=0.0, lag=0)
    assert ret.iloc[1] == pytest.approx(0.10)


def test_costs_charged_on_turnover():
    idx, R, rf = _frame()
    w = pd.DataFrame({"A": [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]}, index=idx)
    free = simulate(w, R, rf, cost_bps=0.0, lag=0)
    paid = simulate(w, R, rf, cost_bps=10.0, lag=0)
    assert (free - paid).sum() > 0


def test_leverage_pays_borrow_and_cash_earns_rf():
    idx, R, rf = _frame()
    rf = pd.Series(0.0001, index=idx)
    w = pd.DataFrame({"A": [0.0] * 6}, index=idx)
    assert simulate(w, R, rf, cost_bps=0.0, lag=0).iloc[1] == pytest.approx(0.0001)
    w2 = pd.DataFrame({"A": [2.0] * 6}, index=idx)
    r2 = simulate(w2, R, rf, cost_bps=0.0, borrow_spread=0.0252, lag=0).iloc[1]
    assert r2 == pytest.approx(0.20 - (0.0001 + 0.0001))


def test_exposure_maps_to_cash_account_holdings():
    w = exposure_to_weights(pd.Series([0.5, 1.0, 2.0, 3.0, 4.0]), "SPY")
    expo = w["SPY"] + 3 * w["SPYx3"]
    assert list(expo) == pytest.approx([0.5, 1.0, 2.0, 3.0, 3.0])
    assert ((w.sum(axis=1)) <= 1.0 + 1e-12).all()


def test_turn_of_month_window():
    idx = pd.bdate_range("2021-01-25", "2021-02-10")
    R = pd.DataFrame({"SPY": 0.0}, index=idx)
    w = turn_of_month(R, "SPY", 1, 2, 1)["SPY"]
    # row t says whether to hold over day t+1: last day of Jan, first two of Feb
    held_next = [idx[i + 1] for i in range(len(idx) - 1) if w.iloc[i] == 1]
    assert held_next == [pd.Timestamp("2021-01-29"), pd.Timestamp("2021-02-01"), pd.Timestamp("2021-02-02")]


def test_walk_forward_uses_only_past_years():
    idx = pd.bdate_range("2010-01-01", "2014-12-31")
    rf = pd.Series(0.0, index=idx)
    rng = np.random.default_rng(0)
    good_early = pd.Series(np.where(idx.year < 2013, 0.001, -0.001) + rng.normal(0, 0.001, len(idx)), index=idx)
    flat = pd.Series(rng.normal(0.0001, 0.001, len(idx)), index=idx)
    oos, picks = walk_forward({"early": good_early, "flat": flat}, rf, 2013, 2014)
    assert [y for y, _ in picks] == [2013, 2014]
    assert picks[0][1] == "early"  # chosen on 2010-2012 only, even though it loses in 2013
    assert perf(oos, rf).cagr < 0.5


def test_swing_points_are_known_only_after_confirmation():
    from rh_agent.research.strategies import swing_points

    idx = pd.bdate_range("2021-01-01", periods=9)
    high = pd.Series([1, 2, 5, 2, 1, 1, 1, 1, 1], index=idx, dtype=float)
    low = high - 0.5
    sh, _ = swing_points(high, low, 2)
    # peak on day 2 needs days 3 and 4 to confirm it, so the level appears on day 4, not before
    assert sh.iloc[:4].isna().all()
    assert sh.iloc[4] == 5.0


def test_donchian_uses_prior_days_only():
    from rh_agent.research.strategies import donchian

    idx = pd.bdate_range("2021-01-01", periods=6)
    close = pd.DataFrame({"SPY": [10, 10, 10, 11, 9, 9]}, index=idx, dtype=float)
    high, low = close + 0.1, close - 0.1
    w = donchian(high, low, close, "SPY", 3, 2, 1)["SPY"]
    assert list(w) == [0, 0, 0, 1, 0, 0]
