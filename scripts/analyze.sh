#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python run_unified_benchmark.py --mode analyze
