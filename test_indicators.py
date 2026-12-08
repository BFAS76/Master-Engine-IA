from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.engine import InstitutionalEngine


def make_bars(close):
    close = np.asarray(close, dtype=float)
    return pd.DataFrame({
        "Open": close,
        "High": close + np.linspace(0.5, 2.0, len(close)),
        "Low": close - 0.5,
        "Close": close,
        "Volume": 1000,
    })


def reference_ema(values, period):
    alpha = 2 / (period + 1)
    out = [values[0]]
    for value in values[1:]:
        out.append(alpha * value + (1 - alpha) * out[-1])
    return np.asarray(out)


def reference_rma(values, period):
    value = sum(values[:period]) / period
    for x in values[period:]:
        value = (value * (period - 1) + x) / period
    return value


def test_classical_indicators_on_mixed_history():
    prices = 100 + np.r_[0, np.cumsum(np.r_[np.full(210, 1), np.full(14, -0.45),
                                            np.full(12, 2), np.full(4, -2.5)])]
    source = make_bars(prices)
    frame, stats, *_ = InstitutionalEngine(source).processar_tudo()
    changes = np.diff(prices)
    gain = reference_rma(np.maximum(changes, 0), 14)
    loss = reference_rma(np.maximum(-changes, 0), 14)
    previous = np.r_[prices[0], prices[:-1]]
    tr = np.maximum.reduce([
        source.High - source.Low, abs(source.High - previous), abs(source.Low - previous),
    ])
    macd = reference_ema(prices, 12) - reference_ema(prices, 26)
    signal = reference_ema(macd, 9)
    typical = ((source.High + source.Low + source.Close) / 3).iloc[-20:].to_numpy()
    mean = typical.mean()

    assert stats["rsi"] == pytest.approx(100 * gain / (gain + loss))
    assert stats["atr"] == pytest.approx(reference_rma(tr, 14))
    assert frame["EMA_200"].to_numpy() == pytest.approx(reference_ema(prices, 200))
    assert frame["MACD"].to_numpy() == pytest.approx(macd)
    assert frame["MACD_Signal"].to_numpy() == pytest.approx(signal)
    assert frame["MACD_Histogram"].to_numpy() == pytest.approx(macd - signal)
    assert stats["cci"] == pytest.approx((typical[-1] - mean) / (0.015 * abs(typical - mean).mean()))
    assert stats["prob_alta"] + stats["prob_baixa"] + stats["prob_empate"] == pytest.approx(100)


def test_flat_market_has_neutral_rsi_macd_and_only_monte_carlo_ties():
    frame = make_bars(np.full(40, 100))
    frame["High"], frame["Low"] = 101, 99
    _, stats, *_ = InstitutionalEngine(frame).processar_tudo()
    assert stats["rsi"] == 50
    assert stats["macd"] == "NEUTRO"
    assert stats["cci"] == 0
    assert (stats["prob_alta"], stats["prob_baixa"], stats["prob_empate"]) == (0, 0, 100)


def test_monte_carlo_counts_each_direction_and_ties_separately(monkeypatch):
    def fixed_samples(drift, volatility, count):
        assert count == 8000
        return np.repeat([0.01, -0.01, 0], [2800, 2000, 3200])

    monkeypatch.setattr(np.random, "default_rng", lambda **_: SimpleNamespace(normal=fixed_samples))
    _, stats, *_ = InstitutionalEngine(make_bars(np.arange(100.0, 141.0))).processar_tudo()
    assert (stats["prob_alta"], stats["prob_baixa"], stats["prob_empate"]) == (35, 25, 40)
