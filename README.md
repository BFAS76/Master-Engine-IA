# BFAS76 Charts — Master Engine IA

Dashboard Streamlit de análise técnica com dados obtidos através do Yahoo Finance e um widget TradingView incorporado.

A atualização, disponibilidade e latência dependem dos fornecedores; os dados Yahoo podem permanecer em cache até uma hora.

## Funcionalidades

- **Indicadores calculados**: RSI, MACD, EMA-200, SMA-20, Stochastic, CCI, Williams %R e ATR
- **Score direcional**: resumo heurístico baseado em RSI, MACD e EMA-200; não corresponde a 44 sinais independentes
- **Heurísticas SMC**: zonas de Order Block desenhadas no gráfico e contagens textuais de Fair Value Gaps e Breaks of Structure
- **Resumos heurísticos**: Wyckoff, Elliott e Dow, derivados de RSI e tendência
- **Padrões Harmónicos**: Gartley, Bat e Crab, validados por estrutura XABCD com pivôs alternados, rácios internos, endpoint AD/XA e conclusão nas últimas 200 velas
- **Simulação**: 8 000 cenários baseados no drift e na volatilidade dos log-retornos históricos, apresentados como cenários acima e abaixo do preço atual
- **Gestão de risco direcional**: SL e TP1/TP2/TP3 derivados do ATR para cenários de COMPRA ou VENDA; omitidos quando os cenários ficam exatamente equilibrados e a interface apresenta NEUTRO
- **Dois gráficos**: widget TradingView incorporado e gráfico analítico Plotly separado, com indicadores e overlays calculados pelo projeto
- **Ativos**: 49 ativos pré-configurados em cinco categorias, além de entrada manual para tickers compatíveis com o Yahoo Finance

A simulação não constitui previsão validada nem probabilidade calibrada de sucesso.

O widget TradingView é independente e não alimenta o motor de análise baseado nos dados do Yahoo Finance nem o gráfico Plotly.

### Timeframes

A análise Yahoo Finance suporta atualmente 5m, 15m, 1h e 1d.

A opção 4h está exposta na interface, mas necessita de correção ou agregação local antes de ser considerada suportada pelo fluxo Yahoo Finance.

## Instalação local

```bash
git clone https://github.com/BFAS76/Master-Engine-IA.git
cd Master-Engine-IA
python -m venv .venv
```

Ativa o ambiente virtual:

```bash
# Linux, macOS ou Codespaces
source .venv/bin/activate

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

Instala as dependências e inicia a aplicação:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Abre em http://localhost:8501

## GitHub Codespaces

O projeto inclui configuração de Codespaces para preparar dependências, iniciar Streamlit e encaminhar a porta 8501; o arranque depende da conclusão bem-sucedida da preparação do ambiente.

## TradingView Desktop local

O painel **TradingView Desktop · leitura do gráfico** usa o leitor incluído em
`src/tradingview-reader.mjs`. Requer Node.js 22 ou superior no PATH e um gráfico aberto
no TradingView Desktop com depuração em `127.0.0.1:9222`. Corre o dashboard
na mesma máquina com `python -m streamlit run app.py --server.address 127.0.0.1`
e carrega em **Ler gráfico aberto**.

O painel mostra velas com hora UTC e os valores da Janela de Dados. O leitor
não devolve a hora da vela dos indicadores. A fonte de dados do motor
de análise continua a ser o Yahoo Finance.

## Estrutura

```text
app.py                  # Entrypoint UI (Streamlit)
src/
  engine.py             # Motor matemático
  chart.py              # Gráfico analítico Plotly e padrões harmónicos
  assets.py             # Ativos pré-configurados por categoria
requirements.txt        # Dependências Python, algumas fixadas e outras com versão mínima
packages.txt            # Pacotes de sistema para o devcontainer
test_run.py             # Testes do motor e da interface
test_ob.py              # Testes de ATR e Order Blocks
test_harmonic.py        # Testes harmónicos e do gráfico
.devcontainer/
  devcontainer.json     # Configuração GitHub Codespaces
```

## Criado por BFAS76 ©
