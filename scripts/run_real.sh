#!/usr/bin/env bash
# Real-data experiment of docs/EXPERIMENT_SPEC.md: download, development run, final test.
#
#   MDP_DIR=../market-data-pipeline scripts/run_real.sh
#
# MDP_DIR is a checkout of market-data-pipeline v0.1.0 whose .env holds your own Alpaca keys; that
# tool reads them, this one never does. Bars go to DATA_DIR and must not be committed.
set -euo pipefail
cd "$(dirname "$0")/.."

: "${MDP_DIR:?set MDP_DIR to a checkout of market-data-pipeline}"
DATA_DIR="$(mkdir -p "${DATA_DIR:-data/real}" && cd "${DATA_DIR:-data/real}" && pwd)"
OUT_DIR="${OUT_DIR:-out/real}"
CONFIG=configs/real_etf.toml
SYMBOLS=SPY,QQQ,IWM,DIA,EFA,EEM,TLT,GLD,XLE,XLF

fetch() { # end date (exclusive), output file
  uv run --directory "$MDP_DIR" mdp update --provider alpaca --feed sip --adjustment all \
    --symbols "$SYMBOLS" --timeframe 1Day --start 2016-01-01 --end "$1" --data "$DATA_DIR/store"
  uv run --directory "$MDP_DIR" mdp check --dataset alpaca-sip-all --data "$DATA_DIR/store" \
    --report-dir "$DATA_DIR/quality" ||
    echo "Quality findings above; the loader still refuses missing or duplicate bars."
  uv run --directory "$MDP_DIR" mdp query --dataset alpaca-sip-all --symbols "$SYMBOLS" \
    --end "$1" --data "$DATA_DIR/store" --out "$DATA_DIR/$2"
}

# The bars of the final test are not even downloaded before the development run is done.
fetch 2024-01-01 dev.parquet
uv run mlwf run "$CONFIG" --bars "$DATA_DIR/dev.parquet" --out "$OUT_DIR"

# The run of record had no bar for 2026-12-31 yet; see "Amendments" in the spec.
fetch 2026-12-31 all.parquet
uv run mlwf run "$CONFIG" --bars "$DATA_DIR/all.parquet" --out "$OUT_DIR" --open-final
