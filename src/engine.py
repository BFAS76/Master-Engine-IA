import numpy as np
import pandas as pd
from scipy.signal import argrelextrema


def _wilder_average(values: pd.Series, period: int) -> pd.Series:
    first = int(values.notna().argmax())
    seed_position = first + period - 1
    seeded = values.copy()
    seeded.iloc[:seed_position] = np.nan
    seeded.iloc[seed_position] = values.iloc[first:seed_position + 1].mean()
    return seeded.ewm(alpha=1 / period, adjust=False).mean()


class InstitutionalEngine:
    _REQUIRED_COLUMNS = {"Open", "High", "Low", "Close", "Volume"}
    _BARS_PER_DAY = {"5m": 288, "15m": 96, "1h": 24, "4h": 6, "1d": 1}

    def __init__(self, df: pd.DataFrame, timeframe: str | None = None):
        self._validate_input(df)
        self.df = df.copy()
        self.timeframe = timeframe or self._infer_timeframe(df.index)
        if self.timeframe not in self._BARS_PER_DAY:
            supported = ", ".join(self._BARS_PER_DAY)
            raise ValueError(f"Unsupported timeframe {self.timeframe!r}; expected one of: {supported}")

    @classmethod
    def _validate_input(cls, df: pd.DataFrame) -> None:
        if not isinstance(df, pd.DataFrame):
            raise ValueError("OHLCV input must be a pandas DataFrame")

        missing = cls._REQUIRED_COLUMNS.difference(df.columns)
        if missing:
            names = ", ".join(sorted(missing))
            raise ValueError(f"OHLCV input is missing required columns: {names}")
        if len(df) < 20:
            raise ValueError("OHLCV input requires at least 20 candles")

        values = df[list(cls._REQUIRED_COLUMNS)].apply(pd.to_numeric, errors="coerce")
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError("OHLCV input must contain only finite numeric values")

    @staticmethod
    def _infer_timeframe(index: pd.Index) -> str:
        if not isinstance(index, pd.DatetimeIndex) or len(index) < 2:
            return "1d"

        seconds = float(index.to_series().diff().dropna().median().total_seconds())
        candidates = {300: "5m", 900: "15m", 3600: "1h", 14400: "4h", 86400: "1d"}
        return min(candidates.items(), key=lambda item: abs(item[0] - seconds))[1]

    def processar_tudo(self) -> tuple[pd.DataFrame, dict, np.ndarray, np.ndarray]:
        df = self.df
        close, high, low = df["Close"], df["High"], df["Low"]

        preco_atual = float(close.iloc[-1])
        bars_per_day = self._BARS_PER_DAY[self.timeframe]
        lookback_position = max(0, len(close) - bars_per_day - 1)
        preco_24h_atras = float(close.iloc[lookback_position])
        var_24h = (preco_atual - preco_24h_atras) / preco_24h_atras * 100
        alta_24h = float(high.tail(20).max())
        baixa_24h = float(low.tail(20).min())

        df["EMA_200"] = close.ewm(span=200, adjust=False).mean()
        df["SMA_20"] = close.rolling(20).mean()
        previous_close = close.shift(1)
        true_range = pd.concat(
            [
                high - low,
                (high - previous_close).abs(),
                (low - previous_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        df["ATR"] = _wilder_average(true_range, 14)

        delta = close.diff()
        gain = _wilder_average(delta.clip(lower=0), 14)
        loss = _wilder_average(-delta.clip(upper=0), 14)
        movement = gain + loss
        rsi = (100 * gain / movement).mask(movement.eq(0), 50.0)
        df["RSI"] = rsi

        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        df["MACD"] = ema12 - ema26
        df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
        df["MACD_Histogram"] = df["MACD"] - df["MACD_Signal"]
        histogram = float(df["MACD_Histogram"].iloc[-1])
        macd_sinal = "NEUTRO"
        if histogram > 0:
            macd_sinal = "COMPRA"
        elif histogram < 0:
            macd_sinal = "VENDA"

        stoch_k = (
            (close - low.rolling(14).min())
            / (high.rolling(14).max() - low.rolling(14).min())
        ) * 100
        stoch_d = stoch_k.rolling(3).mean()
        typical_price = (high + low + close) / 3
        cci_window = typical_price.rolling(20)
        deviation = cci_window.apply(lambda values: np.mean(np.abs(values - values.mean())), raw=True)
        cci = ((typical_price - cci_window.mean()) / (0.015 * deviation)).mask(deviation.eq(0), 0.0)
        df["CCI"] = cci
        williams_r = (
            (high.rolling(14).max() - close)
            / (high.rolling(14).max() - low.rolling(14).min())
        ) * -100

        returns = close.pct_change().dropna()
        vol_std = float(returns.std()) if len(returns) > 1 else 1e-10
        annual_periods = 252 * bars_per_day
        volatilidade_anual = vol_std * np.sqrt(annual_periods) * 100
        retorno_total = (float(close.iloc[-1]) / float(close.iloc[0]) - 1) * 100
        sharpe = (
            (float(returns.mean()) / vol_std) * np.sqrt(annual_periods)
            if vol_std != 0
            else 0
        )
        max_drawdown = float((close / close.cummax() - 1).min()) * 100
        win_rate = float((returns > 0).mean()) * 100
        var_95 = float(np.percentile(returns, 5)) * 100

        df["Body"] = (close - df["Open"]).abs()

        # SMC Order Block detection (corrected):
        # Bullish OB = last BEARISH candle before strong bullish impulse (support below price)
        # Bearish OB = last BULLISH candle before strong bearish impulse (resistance above price)
        # Keep the existing SMC threshold until its rules are reviewed separately.
        impulse = true_range.rolling(14).mean() * 1.5
        df["BullishOB"] = (
            (close < df["Open"]) &                          # bearish candle
            (close.shift(-3) > high + impulse.shift(-3))   # strong up move within 3 candles
        )
        df["BearishOB"] = (
            (close > df["Open"]) &                          # bullish candle
            (close.shift(-3) < low - impulse.shift(-3))    # strong down move within 3 candles
        )
        # Keep legacy OB column for stats count
        df["OB"] = df["BullishOB"] | df["BearishOB"]

        fvg_count = int(
            (low.shift(-1) > high.shift(1)).sum() + (high.shift(-1) < low.shift(1)).sum()
        )
        bos_count = int((close > high.shift(1).rolling(10).max()).sum())

        highs_idx = argrelextrema(high.values, np.greater, order=5)[0]
        lows_idx = argrelextrema(low.values, np.less, order=5)[0]
        u_h = float(high.iloc[highs_idx[-1]]) if len(highs_idx) > 0 else float(high.max())
        u_l = float(low.iloc[lows_idx[-1]]) if len(lows_idx) > 0 else float(low.min())
        retracao_fibo = abs(u_h - preco_atual) / (abs(u_h - u_l) + 1e-10)

        # Monte Carlo — retorno observado como drift e seed fixa para reprodutibilidade
        log_returns = np.log(close / close.shift(1)).dropna()
        drift = float(log_returns.mean()) if not log_returns.empty else 0.0
        log_vol = float(log_returns.std()) if len(log_returns) > 1 else 0.0
        rng = np.random.default_rng(seed=42)
        sims = preco_atual * np.exp(rng.normal(drift, log_vol, 8_000))
        prob_alta = float((sims > preco_atual).mean()) * 100
        prob_baixa = float((sims < preco_atual).mean()) * 100
        prob_empate = float((sims == preco_atual).mean()) * 100

        sinal_c = (
            int(float(rsi.iloc[-1]) / 10)
            + (4 if macd_sinal == "COMPRA" else 0)
            + (2 if preco_atual > float(df["EMA_200"].iloc[-1]) else 0)
        )
        sinal_v = (
            int((100 - float(rsi.iloc[-1])) / 10)
            + (4 if macd_sinal == "VENDA" else 0)
            + (2 if preco_atual < float(df["EMA_200"].iloc[-1]) else 0)
        )
        sinal_n = 44 - (sinal_c + sinal_v)

        stats = {
            "preco": preco_atual,
            "var_24h": var_24h,
            "alta_24h": alta_24h,
            "baixa_24h": baixa_24h,
            "rsi": float(rsi.iloc[-1]),
            "macd": macd_sinal,
            "stoch_k": float(stoch_k.iloc[-1]),
            "stoch_d": float(stoch_d.iloc[-1]),
            "cci": float(cci.iloc[-1]),
            "williams_r": float(williams_r.iloc[-1]),
            "atr": float(df["ATR"].iloc[-1]),
            "ret_total": retorno_total,
            "vol_anual": volatilidade_anual,
            "sharpe": sharpe,
            "max_dd": max_drawdown,
            "win_rate": win_rate,
            "var_95": var_95,
            "prob_alta": prob_alta,
            "prob_baixa": prob_baixa,
            "prob_empate": prob_empate,
            "alvo_bull": float(np.percentile(sims, 80)),
            "alvo_med": float(np.median(sims)),
            "alvo_bear": float(np.percentile(sims, 20)),
            "fvg": fvg_count,
            "bos": bos_count,
            "retracao": retracao_fibo,
            "sc": sinal_c,
            "sv": sinal_v,
            "sn": sinal_n,
        }

        return df, stats, highs_idx, lows_idx
