import json
import re
from numbers import Real

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import yfinance as yf

from src.engine import InstitutionalEngine
from src.assets import ASSETS
from src.chart import build_chart
from src.tradingview import TradingViewError, read_snapshot

st.set_page_config(page_title="BFAS76 Charts - Master Engine IA", layout="wide")
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .streamlit-expanderHeader {
        background-color: #161b22;
        color: #58a6ff;
        font-weight: bold;
        border-radius: 5px;
        font-family: Consolas, monospace;
    }
</style>
""", unsafe_allow_html=True)


_PERIODO = {"5m": "5d", "15m": "60d", "1h": "730d", "4h": "730d", "1d": "5y"}
_MANUAL_TICKER_PATTERN = re.compile(r"[A-Z0-9^._=-]{1,32}", re.ASCII)


def validar_ticker_manual(value: str) -> str:
    """Normalize and validate a Yahoo-style ticker accepted at the UI boundary."""
    normalized = value.strip().upper()
    if not _MANUAL_TICKER_PATTERN.fullmatch(normalized):
        raise ValueError("Formato de ticker manual inválido")
    return normalized


def _simulation_direction(prob_alta: float) -> str:
    """Classify a finite simulated percentage without forcing a directional tie."""
    error_message = "prob_alta must be a finite real between 0 and 100"
    if isinstance(prob_alta, (bool, np.bool_)) or not isinstance(prob_alta, Real):
        raise ValueError(error_message)

    try:
        probability = float(prob_alta)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(error_message) from exc

    if not np.isfinite(probability) or not 0.0 <= probability <= 100.0:
        raise ValueError("prob_alta must be a finite real between 0 and 100")
    if probability > 50.0:
        return "ALTA"
    if probability < 50.0:
        return "BAIXA"
    return "NEUTRO"


def _trade_direction(simulation_direction: str) -> str:
    """Map the simulation state to the chart and risk-management direction."""
    mapping = {"ALTA": "COMPRA", "BAIXA": "VENDA", "NEUTRO": "NEUTRO"}
    try:
        return mapping[simulation_direction]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            "simulation_direction must be ALTA, BAIXA, or NEUTRO"
        ) from exc


@st.cache_data(ttl=3600, show_spinner="A carregar dados de mercado...")
def carregar_dados(ticker: str, intervalo: str) -> pd.DataFrame:
    periodo = _PERIODO.get(intervalo, "60d")
    df = yf.download(ticker, period=periodo, interval=intervalo, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def print_terminal(texto: str) -> None:
    st.markdown(
        f'<pre style="font-family:Consolas,monospace;background-color:#0d1117;'
        f'color:#d1d4dc;padding:20px;border:1px solid #30363d;border-radius:5px;'
        f'font-size:13.5px;white-space:pre-wrap;">{texto.strip()}</pre>',
        unsafe_allow_html=True,
    )


# --- SIDEBAR ---
st.sidebar.title("💎 BFAS76 CHARTS IA")
st.sidebar.caption("Institutional Trading Engine | Criado por BFAS76")

categoria = st.sidebar.selectbox("Mercado", list(ASSETS.keys()))
ativo_label = st.sidebar.selectbox("Ativo", list(ASSETS[categoria].keys()))
ticker_yf = ASSETS[categoria][ativo_label]["yf"]
ticker_tv = ASSETS[categoria][ativo_label]["tv"]

tf_map = {"5m": "5", "15m": "15", "1h": "60", "4h": "240", "1d": "D"}
timeframe_str = st.sidebar.selectbox("Timeframe", list(tf_map.keys()), index=1)
tv_interval = tf_map[timeframe_str]

ticker_manual = st.sidebar.text_input("Ticker Manual (Ex: AAPL / EURUSD=X)", "")
if ticker_manual:
    try:
        ticker_validado = validar_ticker_manual(ticker_manual)
    except ValueError:
        st.sidebar.error(
            "Ticker inválido. Use 1–32 caracteres: letras, números, ^, ., _, = ou -."
        )
    else:
        ticker_yf = ticker_validado
        ticker_tv = ticker_validado.replace("=X", "").replace("-USD", "USDT").split(".")[0]
        ativo_label = ticker_validado

def mostrar_tabela_leitura(frame: pd.DataFrame) -> None:
    table = frame.to_html(index=False, escape=True, border=0)
    st.markdown(
        f'<div style="max-height:320px;overflow:auto">{table}</div>',
        unsafe_allow_html=True,
    )


# --- LEITURA DO TRADINGVIEW ---
with st.expander("TradingView Desktop · leitura do gráfico"):
    if st.button("Ler gráfico aberto"):
        try:
            snapshot = read_snapshot()
        except TradingViewError as error:
            st.warning(str(error))
        else:
            resolution = snapshot["resolution"]
            timeframe = f"{resolution} min" if resolution.isdecimal() else resolution
            st.write(f'{snapshot["symbol"]} · {timeframe}')
            bars = pd.DataFrame(snapshot["bars"])[
                ["time_utc", "open", "high", "low", "close", "volume"]
            ]
            mostrar_tabela_leitura(bars)
            fields = [
                {"Indicador": study["name"].strip(), "Campo": name, "Valor": value}
                for study in snapshot["studies"]
                for name, value in study["values"].items()
                if value is not None and str(value).strip()
            ]
            if fields:
                st.caption("Valores da Janela de Dados. A hora da vela dos indicadores não é devolvida.")
                mostrar_tabela_leitura(pd.DataFrame(fields))
            else:
                st.caption("Sem valores de indicadores nesta leitura.")


# --- DADOS + MOTOR ---
df_raw = carregar_dados(ticker_yf, timeframe_str)

if df_raw.empty:
    st.error("Ativo sem dados para este timeframe. Verifique o Ticker ou tente um timeframe maior.")
    st.stop()

engine = InstitutionalEngine(df_raw)
df, s, idx_h, idx_l = engine.processar_tudo()
u = df.iloc[-1]

simulation_direction = _simulation_direction(s["prob_alta"])
direcao = _trade_direction(simulation_direction)
tendencia = "ALTA" if u["Close"] > df["EMA_200"].iloc[-1] else "BAIXA"

if direcao == "NEUTRO":
    sl = tp1 = tp2 = tp3 = None
else:
    r = u["ATR"] * 1.5
    if direcao == "COMPRA":
        sl  = u["Close"] - r
        tp1 = u["Close"] + r
        tp2 = u["Close"] + r * 2
        tp3 = u["Close"] + r * 3
    else:
        sl  = u["Close"] + r
        tp1 = u["Close"] - r
        tp2 = u["Close"] - r * 2
        tp3 = u["Close"] - r * 3

# Order Blocks
lista_obs_texto = ""
for _, row in df[df["OB"]].tail(3).iterrows():
    tipo = "BULLISH OB" if row["Close"] > row["Open"] else "BEARISH OB"
    lista_obs_texto += f"  - {tipo} validado em {row['Close']:.2f}\n"

# Elliott
if tendencia == "ALTA":
    onda_e   = "Onda 3 (Impulso Macro)" if s["rsi"] > 60 else "Onda 4 (Corretiva)" if s["rsi"] < 50 else "Onda 5 (Exaustão)"
    prox_onda = "Onda 4" if "3" in onda_e else "Onda 5" if "4" in onda_e else "Onda A Macro"
    progresso_e = f"{s['rsi']:.0f}%"
else:
    onda_e   = "Onda C (Correção Profunda)" if s["rsi"] < 40 else "Onda B (Pullback)"
    prox_onda = "Ciclo 1" if "C" in onda_e else "Onda C"
    progresso_e = f"{100 - s['rsi']:.0f}%"

# Wyckoff
if s["rsi"] < 40 and tendencia == "BAIXA":
    fase_w, c_man = "ACUMULAÇÃO (Spring Fase C)", "INJETANDO LIQUIDEZ"
elif s["rsi"] > 60 and tendencia == "ALTA":
    fase_w, c_man = "DISTRIBUIÇÃO (Upthrust Fase C)", "RETIRANDO LIQUIDEZ"
else:
    fase_w, c_man = "TENDÊNCIA (markup/markdown)", "ACOMPANHANDO A TENDÊNCIA"

# --- GRÁFICO TRADINGVIEW ---
st.subheader(f"📈 Gráfico Oficial - {ativo_label} | by BFAS76 Charts")
ticker_tv_json = json.dumps(ticker_tv, ensure_ascii=True)
tv_interval_json = json.dumps(tv_interval, ensure_ascii=True)
components.html(f"""
<div class="tradingview-widget-container" style="height:650px;width:100%">
  <div id="tv_chart_main" style="height:calc(100% - 32px);width:100%"></div>
  <script src="https://s3.tradingview.com/tv.js"></script>
  <script>
  new TradingView.widget({{
    "autosize": true, "symbol": {ticker_tv_json}, "interval": {tv_interval_json},
    "timezone": "Etc/UTC", "theme": "dark", "style": "1", "locale": "pt",
    "enable_publishing": false, "hide_side_toolbar": false,
    "allow_symbol_change": true, "backgroundColor": "#0e1117",
    "gridColor": "#1f2937", "toolbar_bg": "#161b22",
    "container_id": "tv_chart_main"
  }});
  </script>
</div>
""", height=650)

# --- GRÁFICO DE ANÁLISE PLOTLY ---
st.markdown("### 📊 Gráfico de Análise - BFAS76 Engine")
fig = build_chart(df, s, sl, tp1, tp2, tp3, direcao, ativo_label, idx_h, idx_l)
st.plotly_chart(fig, use_container_width=True)

# --- MÓDULOS RELATÓRIO ---
st.markdown("### 🔍 Detalhamento Institucional - BFAS76 Charts")

with st.expander("📊 DADOS DE MERCADO E ANÁLISE TÉCNICA"):
    print_terminal(f"""
• Preço Atual (IA): {u['Close']:.2f} (ATR: {u['ATR']:.5f})
• Variação 24h: {s['var_24h']:.2f}% (Alta: {s['alta_24h']:.2f} | Baixa: {s['baixa_24h']:.2f})
• Tendência Principal: {tendencia} | Direção da simulação: {simulation_direction}
• RSI (14): {s['rsi']:.2f} | MACD: {s['macd']}
• Stochastic: {s['stoch_k']:.1f}%K / {s['stoch_d']:.1f}%D
• Pontuação heurística:
  - Pontuação COMPRA: {s['sc']}
  - Pontuação VENDA: {s['sv']}
• Pontuação interna baseada em RSI, MACD e EMA-200; não representa uma contagem de sinais independentes.
    """)

with st.expander("🏦 SMART MONEY CONCEPTS (SMC)"):
    print_terminal(f"""
• Direção predominante da simulação: {simulation_direction}
• Order Blocks (Zonas validadas):
{lista_obs_texto.rstrip()}
• Fair Value Gaps (FVGs): {s['fvg']} zonas macro
• Quebras de Estrutura (BOS): {s['bos']} recentes
    """)

with st.expander("📐 WEGD (Wyckoff, Elliott, Gann, Dow)"):
    print_terminal(f"""
• 📊 WYCKOFF: Fase: {fase_w} | Composite Man: {c_man}
• 🌊 ELLIOTT: {onda_e} (Progresso Fibo: {progresso_e}) | Próxima Onda: {prox_onda}
• 📉 DOW: Tendência Primária {tendencia} | Secundária {tendencia}
    """)

with st.expander("🎯 PADRÕES HARMÓNICOS (Fibonacci)"):
    print_terminal("""
• O gráfico apresenta apenas padrões Gartley, Bat e Crab validados pela estrutura XABCD.
• A qualidade estrutural mede proximidade aos rácios definidos no modelo; não representa probabilidade de sucesso.
    """)

with st.expander("🎲 MONTE CARLO & ESTATÍSTICAS (8000 Simulações)"):
    print_terminal(f"""
• Cenários simulados acima do preço atual: {s['prob_alta']:.1f}%
• Cenários simulados abaixo do preço atual: {s['prob_baixa']:.1f}%
• Simulação baseada no drift e na volatilidade históricos; não constitui previsão validada.
• Alvo Mediano: {s['alvo_med']:.2f}
• Alvo Bullish Extremo: {s['alvo_bull']:.2f} | Alvo Bearish: {s['alvo_bear']:.2f}
• Sharpe Ratio: {s['sharpe']:.2f} | Max Drawdown: {s['max_dd']:.2f}%
    """)

with st.expander("⚠️ CENÁRIO E GESTÃO DE RISCO", expanded=True):
    if direcao == "NEUTRO":
        print_terminal("""
• CENÁRIO DE REFERÊNCIA: NEUTRO

• Cenário neutro: níveis direcionais de entrada, SL e TP não são apresentados.

-- Desenvolvido por BFAS76 Charts ©
        """)
    else:
        rr_ratio = abs(u["Close"] - tp3) / max(abs(u["Close"] - sl), 1e-10)
        print_terminal(f"""
• CENÁRIO DE REFERÊNCIA: {simulation_direction}

• Stop Loss Calculado (ATR): {sl:.2f}
• Take Profit 1 (Seguro 1:1): {tp1:.2f}
• Take Profit 2 (Médio):      {tp2:.2f}
• Take Profit 3 (Swing):      {tp3:.2f}
• Risco/Retorno Recomendado:  1:{rr_ratio:.1f}

-- Desenvolvido por BFAS76 Charts ©
        """)
