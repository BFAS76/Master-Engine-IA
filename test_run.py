from __future__ import annotations

import ast
import hashlib
import json
import runpy
from contextlib import nullcontext
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.engine import InstitutionalEngine
from src.assets import ASSETS


def _configured_assets() -> list[tuple[str, str, str, str]]:
    return [
        (category, label, symbols["yf"], symbols["tv"])
        for category, assets in ASSETS.items()
        for label, symbols in assets.items()
    ]


def test_nasdaq_100_uses_the_official_yahoo_index_symbol() -> None:
    nasdaq = ASSETS["📊 Índices Globais"]["Nasdaq 100"]

    assert nasdaq["yf"] == "^NDX"


def test_nasdaq_100_uses_the_embeddable_tradingview_cfd_proxy() -> None:
    nasdaq = ASSETS["📊 Índices Globais"]["Nasdaq 100"]

    # Visual CFD proxy for the widget; it is not Yahoo ^NDX's data series.
    assert nasdaq["tv"] == "CAPITALCOM:US100"


def test_nasdaq_100_does_not_use_the_composite_for_yahoo() -> None:
    nasdaq = ASSETS["📊 Índices Globais"]["Nasdaq 100"]

    assert nasdaq["yf"] != "^IXIC"


def test_nasdaq_100_does_not_use_the_unavailable_widget_symbol() -> None:
    nasdaq = ASSETS["📊 Índices Globais"]["Nasdaq 100"]

    assert nasdaq["tv"] != "NASDAQ:NDX"


def test_other_asset_mappings_remain_unchanged() -> None:
    other_assets = [entry for entry in _configured_assets() if entry[1] != "Nasdaq 100"]
    serialized = json.dumps(
        other_assets,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    assert hashlib.sha256(serialized).hexdigest().upper() == (
        "1F9B97D6C2A0F1E0A8EBF7D38DEE91222B3025E5FBF39B5EDBFC3CCEB0B41BA2"
    )


def test_asset_catalog_keeps_49_unique_yahoo_and_tradingview_symbols() -> None:
    configured_assets = _configured_assets()

    assert len(configured_assets) == 49
    assert len({entry[2] for entry in configured_assets}) == 49
    assert len({entry[3] for entry in configured_assets}) == 49


def load_simulation_direction():
    """Load the pure app helper without executing the Streamlit application."""
    source = Path("app.py").read_text(encoding="utf-8")
    module = ast.parse(source)
    helper = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "_simulation_direction"
    )
    namespace = {"Real": Real, "np": np}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), "app.py", "exec"), namespace)
    return namespace["_simulation_direction"]


def load_trade_direction():
    """Load the pure trade-direction mapper without executing Streamlit."""
    source = Path("app.py").read_text(encoding="utf-8")
    module = ast.parse(source)
    helper = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "_trade_direction"
    )
    namespace = {}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), "app.py", "exec"), namespace)
    return namespace["_trade_direction"]


def make_ohlcv(close: np.ndarray | list[float], freq: str = "15min") -> pd.DataFrame:
    close_values = np.asarray(close, dtype=float)
    index = pd.date_range("2026-01-01", periods=len(close_values), freq=freq)
    return pd.DataFrame(
        {
            "Open": close_values - 0.25,
            "High": close_values + 1.0,
            "Low": close_values - 1.0,
            "Close": close_values,
            "Volume": np.full(len(close_values), 1_000.0),
        },
        index=index,
    )


def test_monte_carlo_direction_responds_to_observed_trend() -> None:
    rising = InstitutionalEngine(make_ohlcv(np.linspace(100, 160, 240))).processar_tudo()[1]
    falling = InstitutionalEngine(make_ohlcv(np.linspace(160, 100, 240))).processar_tudo()[1]

    assert rising["prob_alta"] > 50.0
    assert falling["prob_alta"] < 50.0
    assert rising["prob_alta"] != falling["prob_alta"]


def test_engine_rejects_missing_ohlcv_columns() -> None:
    invalid = make_ohlcv(np.linspace(100, 120, 40)).drop(columns="Volume")

    with pytest.raises(ValueError, match="OHLCV"):
        InstitutionalEngine(invalid).processar_tudo()


def test_engine_rejects_insufficient_history() -> None:
    insufficient = make_ohlcv(np.linspace(100, 110, 10))

    with pytest.raises(ValueError, match="20"):
        InstitutionalEngine(insufficient).processar_tudo()


def test_intraday_24h_change_uses_the_timeframe() -> None:
    frame = make_ohlcv(np.arange(1.0, 121.0), freq="15min")

    stats = InstitutionalEngine(frame, timeframe="15m").processar_tudo()[1]

    expected = (120.0 - 24.0) / 24.0 * 100.0
    assert stats["var_24h"] == pytest.approx(expected)


def test_annualization_factor_depends_on_timeframe() -> None:
    frame = make_ohlcv(100 + np.sin(np.arange(240)) * 2)

    intraday = InstitutionalEngine(frame, timeframe="15m").processar_tudo()[1]
    daily = InstitutionalEngine(frame, timeframe="1d").processar_tudo()[1]

    assert intraday["vol_anual"] != pytest.approx(daily["vol_anual"])
    assert intraday["sharpe"] != pytest.approx(daily["sharpe"])


@pytest.mark.parametrize(
    ("prob_alta", "expected"),
    ((50.001, "ALTA"), (50.0, "NEUTRO"), (49.999, "BAIXA")),
)
def test_simulation_direction_has_an_explicit_neutral_tie(
    prob_alta: float, expected: str
) -> None:
    assert load_simulation_direction()(prob_alta) == expected


@pytest.mark.parametrize(
    ("up", "down", "expected"),
    [(35, 25, "ALTA"), (25, 35, "BAIXA"), (25, 25, "NEUTRO"), (0, 0, "NEUTRO")],
)
def test_simulation_direction_compares_directional_shares_when_there_are_ties(up, down, expected):
    assert load_simulation_direction()(up, down) == expected


@pytest.mark.parametrize(
    "invalid",
    (True, np.bool_(False), float("nan"), float("inf"), -0.001, 100.001, "50", None),
)
def test_simulation_direction_rejects_invalid_probabilities(invalid) -> None:
    with pytest.raises(ValueError):
        load_simulation_direction()(invalid)


@pytest.mark.parametrize("invalid", (10**400, -(10**400)))
def test_simulation_direction_rejects_overflow_with_consistent_error(invalid) -> None:
    with pytest.raises(
        ValueError,
        match="^prob_alta must be a finite real between 0 and 100$",
    ):
        load_simulation_direction()(invalid)


@pytest.mark.parametrize(
    ("simulation_direction", "expected"),
    (("ALTA", "COMPRA"), ("BAIXA", "VENDA"), ("NEUTRO", "NEUTRO")),
)
def test_trade_direction_maps_simulation_state(
    simulation_direction: str, expected: str,
) -> None:
    assert load_trade_direction()(simulation_direction) == expected


def test_trade_direction_rejects_unknown_state() -> None:
    with pytest.raises(
        ValueError,
        match="^simulation_direction must be ALTA, BAIXA, or NEUTRO$",
    ):
        load_trade_direction()("LATERAL")


class FailingAtr:
    """Allow display but fail if the neutral path uses ATR arithmetically."""

    def __format__(self, _format_spec: str) -> str:
        return "ATR_SENTINEL"

    def __float__(self) -> float:
        raise AssertionError("neutral scenario must not convert ATR")

    def __mul__(self, _other):
        raise AssertionError("neutral scenario must not multiply ATR")

    def __rmul__(self, _other):
        raise AssertionError("neutral scenario must not multiply ATR")


def run_controlled_app_scenario(
    monkeypatch: pytest.MonkeyPatch,
    prob_alta: float,
    atr_value,
) -> str:
    """Execute app.py with local deterministic substitutes and capture its risk output."""
    import src.chart as chart_module
    import src.engine as engine_module
    import streamlit as st
    import streamlit.components.v1 as components
    import yfinance as yf

    frame = make_ohlcv(np.linspace(100.0, 110.0, 40))
    frame["EMA_200"] = frame["Close"] - 1.0
    frame["ATR"] = pd.Series([atr_value] * len(frame), index=frame.index, dtype=object)
    frame["OB"] = False
    stats = {
        "prob_alta": prob_alta,
        "prob_baixa": 100.0 - prob_alta,
        "rsi": 55.0,
        "var_24h": 1.0,
        "alta_24h": 111.0,
        "baixa_24h": 99.0,
        "macd": "POSITIVO",
        "stoch_k": 50.0,
        "stoch_d": 48.0,
        "sc": 10,
        "sv": 8,
        "sn": 26,
        "fvg": 0,
        "bos": 0,
        "alvo_med": 110.0,
        "alvo_bull": 115.0,
        "alvo_bear": 95.0,
        "sharpe": 1.0,
        "max_dd": -5.0,
    }
    plotly_calls: list[object] = []
    embedded_charts: list[str] = []
    rendered_markdown: list[str] = []

    class EngineStub:
        def __init__(self, _frame, timeframe=None):
            self.timeframe = timeframe

        def processar_tudo(self):
            return frame.copy(), stats.copy(), np.array([]), np.array([])

    def cache_data_passthrough(*_args, **_kwargs):
        return lambda function: function

    def selectbox(_label, options, index=0, **_kwargs):
        return list(options)[index]

    monkeypatch.setattr(engine_module, "InstitutionalEngine", EngineStub)
    monkeypatch.setattr(chart_module, "build_chart", lambda *_args: object())
    monkeypatch.setattr(st, "set_page_config", lambda **_kwargs: None)
    monkeypatch.setattr(
        st, "markdown", lambda text, **_kwargs: rendered_markdown.append(str(text))
    )
    monkeypatch.setattr(st, "cache_data", cache_data_passthrough)
    monkeypatch.setattr(st, "subheader", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(st, "plotly_chart", lambda fig, **_kwargs: plotly_calls.append(fig))
    monkeypatch.setattr(st, "expander", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(st.sidebar, "title", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(st.sidebar, "caption", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(st.sidebar, "selectbox", selectbox)
    monkeypatch.setattr(st.sidebar, "text_input", lambda *_args, **_kwargs: "")
    monkeypatch.setattr(components, "html", lambda html, **_kwargs: embedded_charts.append(html))
    monkeypatch.setattr(yf, "download", lambda *_args, **_kwargs: frame.copy())

    runpy.run_path("app.py", run_name="__test_neutral_app__")

    assert not plotly_calls
    assert len(embedded_charts) == 1
    assert "new TradingView.widget" in embedded_charts[0]
    risk_output = next(
        text for text in rendered_markdown if "CENÁRIO DE REFERÊNCIA" in text
    )
    return risk_output


@pytest.mark.parametrize(
    ("prob_alta", "expected_scenario", "expected_levels"),
    (
        (49.999, "BAIXA", (113.0, 107.0, 104.0, 101.0)),
        (50.001, "ALTA", (107.0, 113.0, 116.0, 119.0)),
    ),
)
def test_directional_scenarios_preserve_risk_levels(
    monkeypatch: pytest.MonkeyPatch,
    prob_alta: float,
    expected_scenario: str,
    expected_levels: tuple[float, ...],
) -> None:
    risk_output = run_controlled_app_scenario(monkeypatch, prob_alta, 2.0)

    assert f"CENÁRIO DE REFERÊNCIA: {expected_scenario}" in risk_output
    labels = (
        "Stop Loss Calculado (ATR)",
        "Take Profit 1 (Seguro 1:1)",
        "Take Profit 2 (Médio)",
        "Take Profit 3 (Swing)",
    )
    for label, level in zip(labels, expected_levels):
        assert any(line.startswith(f"\u2022 {label}:") and line.rsplit(":", 1)[1].strip() == f"{level:.2f}"
                   for line in risk_output.splitlines())
    assert "Risco/Retorno Recomendado" in risk_output


def test_neutral_scenario_omits_directional_risk_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    risk_output = run_controlled_app_scenario(monkeypatch, 50.0, 2.0)
    assert "CENÁRIO DE REFERÊNCIA: NEUTRO" in risk_output
    assert (
        "Cenário neutro: níveis direcionais de entrada, SL e TP não são apresentados."
        in risk_output
    )
    assert not any(
        prohibited in risk_output
        for prohibited in (
            "Stop Loss Calculado", "Take Profit 1", "Take Profit 2", "Take Profit 3",
            "Risco/Retorno Recomendado", "▲ COMPRA", "▼ VENDA",
        )
    )


def test_neutral_scenario_does_not_use_atr_for_directional_calculation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    risk_output = run_controlled_app_scenario(monkeypatch, 50.0, FailingAtr())
    assert "CENÁRIO DE REFERÊNCIA: NEUTRO" in risk_output


@pytest.mark.parametrize(
    "prohibited",
    (
        "Cypher",
        "Shark",
        "fib_ratios",
        "Confiança Institucional",
        "Viés Institucional",
        "VEREDICTO FINAL",
        "Probabilidade de Alta",
        "Probabilidade de Baixa",
        "Sinal Geral: {direcao}",
    ),
)
def test_app_omits_unsupported_patterns_and_confidence_claims(prohibited: str) -> None:
    assert prohibited not in Path("app.py").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "required",
    (
        "Cenários simulados acima do preço atual",
        "Cenários simulados abaixo do preço atual",
        "Direção predominante da simulação",
        "CENÁRIO DE REFERÊNCIA",
        "CENÁRIO E GESTÃO DE RISCO",
        "Simulação baseada no drift e na volatilidade históricos; não constitui previsão validada.",
    ),
)
def test_app_contains_honest_simulation_language(required: str) -> None:
    assert required in Path("app.py").read_text(encoding="utf-8")


def test_app_presents_directional_score_as_internal_heuristic() -> None:
    source = Path("app.py").read_text(encoding="utf-8")

    assert "Pontuação heurística" in source
    assert "Pontuação COMPRA" in source
    assert "Pontuação VENDA" in source
    assert (
        "Pontuação interna baseada em RSI, MACD e EMA-200; não representa uma "
        "contagem de sinais independentes."
    ) in source


def test_app_does_not_present_a_total_or_neutral_signal_count() -> None:
    source = Path("app.py").read_text(encoding="utf-8")

    assert "Sinais Totais (44)" not in source
    assert "44 sinais" not in source
    assert "sinais neutros" not in source.lower()
    assert "{s['sn']} NEUTRO" not in source


def test_manual_ticker_cannot_inject_javascript(monkeypatch: pytest.MonkeyPatch) -> None:
    import streamlit as st
    import streamlit.components.v1 as components
    import yfinance as yf

    payload = 'EURUSD";alert(1);//'
    rendered_html: list[str] = []
    frame = make_ohlcv(np.linspace(100, 130, 240))

    def cache_data_passthrough(*_args, **_kwargs):
        return lambda function: function

    def selectbox(_label, options, index=0, **_kwargs):
        return list(options)[index]

    monkeypatch.setattr(st, "set_page_config", lambda **_kwargs: None)
    monkeypatch.setattr(st, "markdown", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(st, "cache_data", cache_data_passthrough)
    monkeypatch.setattr(st, "subheader", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(st, "plotly_chart", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(st, "expander", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(st.sidebar, "title", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(st.sidebar, "caption", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(st.sidebar, "selectbox", selectbox)
    monkeypatch.setattr(st.sidebar, "text_input", lambda *_args, **_kwargs: payload)
    monkeypatch.setattr(components, "html", lambda html, **_kwargs: rendered_html.append(html))
    monkeypatch.setattr(yf, "download", lambda *_args, **_kwargs: frame.copy())

    runpy.run_path("app.py", run_name="__test_app__")

    assert rendered_html
    assert "alert(1)" not in rendered_html[0]
