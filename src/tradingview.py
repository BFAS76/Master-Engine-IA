"""Read the current TradingView Desktop chart through the bundled local reader."""

import json
import subprocess
from pathlib import Path


_READER = Path(__file__).with_name("tradingview-reader.mjs")
_READ_SNAPSHOT = """
const {runCommand} = await import(process.argv[1]);
const before = await runCommand("state");
const candles = await runCommand("ohlcv");
const studies = await runCommand("studies");
const after = await runCommand("state");
for (const read of [candles, after]) {
  if (read.href !== before.href || read.symbol !== before.symbol ||
      read.resolution !== before.resolution) {
    throw new Error("TradingView chart changed during the read");
  }
}
if (!Array.isArray(studies)) throw new Error("Invalid TradingView studies");
console.log(JSON.stringify({
  symbol: candles.symbol,
  resolution: candles.resolution,
  bars: candles.bars,
  studies,
}));
"""


class TradingViewError(Exception):
    """The local chart snapshot could not be read."""


def read_snapshot() -> dict:
    """Return candles and displayed studies from a single chart context."""
    try:
        result = subprocess.run(
            ["node", "--input-type=module", "--eval", _READ_SNAPSHOT, _READER.as_uri()],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=24,
            check=False,
        )
    except FileNotFoundError as exc:
        raise TradingViewError("O Node.js não foi encontrado no PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise TradingViewError("O TradingView não respondeu dentro do tempo limite.") from exc
    except (OSError, UnicodeError) as exc:
        raise TradingViewError("O leitor local do TradingView não pôde ser executado.") from exc

    if result.returncode:
        if "chart changed during the read" in result.stderr:
            raise TradingViewError("O gráfico mudou durante a leitura. Tenta novamente.")
        raise TradingViewError(
            "Não foi possível ler o gráfico. Confirma que está aberto no TradingView Desktop "
            "com a depuração local em 127.0.0.1:9222 e que o Node.js é compatível."
        )
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise TradingViewError("O leitor devolveu uma resposta inválida.") from exc
