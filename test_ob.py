from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.engine import InstitutionalEngine


def make_gap_frame() -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=20, freq="1D")
    close = np.full(20, 100.0)
    high = np.full(20, 101.0)
    low = np.full(20, 99.0)
    open_ = np.full(20, 100.0)
    open_[-1], high[-1], low[-1], close[-1] = 120.0, 121.0, 119.0, 120.0
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": 1_000.0},
        index=index,
    )


def test_atr_uses_true_range_and_includes_price_gaps() -> None:
    processed, *_ = InstitutionalEngine(make_gap_frame()).processar_tudo()

    expected_last_atr = (13 * 2.0 + 21.0) / 14.0
    assert processed["ATR"].iloc[-1] == pytest.approx(expected_last_atr)


def test_order_blocks_do_not_require_network_data() -> None:
    frame = make_gap_frame()

    processed, *_ = InstitutionalEngine(frame).processar_tudo()

    assert processed["OB"].dtype == bool
    assert processed["OB"].index.equals(frame.index)
