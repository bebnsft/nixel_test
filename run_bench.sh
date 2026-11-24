#!/bin/bash
# Run on your Mac: ./run_bench.sh <SciFi-IP> [tests...]   (default tests: probe throughput noise)
set -e
cd "$(dirname "$0")"
IP="${1:?usage: ./run_bench.sh <SciFi 2 IP address> [probe throughput noise ...]}"; shift || true
TESTS="${*:-probe throughput noise}"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  ./.venv/bin/pip install -q --upgrade pip
  ./.venv/bin/pip install -q -e ".[all]"
fi
./.venv/bin/python run.py $TESTS --uri "$IP" --yes
./.venv/bin/python -m nixel_data sessions
