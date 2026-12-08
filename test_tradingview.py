import json
import subprocess
from pathlib import Path

import pytest

from src import tradingview


def test_reads_packaged_reader_and_preserves_indicator_strings(monkeypatch):
    payload = {
        "symbol": "CAPITALCOM:NAS100", "resolution": "1",
        "bars": [{"time_utc": "2026-11-20T15:26:00.000Z", "close": 25917.2}],
        "studies": [{"name": "Falkon Eyes", "values": {"Heikin-Ashi": "25.456,2",
                                                     "Heikin-Ashi (2)": "25.456,2"}}],
    }

    def run(args, **kwargs):
        assert args[0] == "node"
        assert args[-1].endswith("/src/tradingview-reader.mjs")
        assert "tradingview-readonly-poc" not in args[-1]
        assert kwargs["timeout"] > 0
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(payload), stderr="")

    assert Path(tradingview.__file__).with_name("tradingview-reader.mjs").is_file()
    monkeypatch.setattr(tradingview.subprocess, "run", run)
    assert tradingview.read_snapshot() == payload


@pytest.mark.parametrize("failure", [FileNotFoundError(), subprocess.TimeoutExpired("node", 24)])
def test_reader_reports_unavailable_runtime_or_timeout(monkeypatch, failure):
    def run(*args, **kwargs):
        raise failure

    monkeypatch.setattr(tradingview.subprocess, "run", run)
    with pytest.raises(tradingview.TradingViewError):
        tradingview.read_snapshot()
