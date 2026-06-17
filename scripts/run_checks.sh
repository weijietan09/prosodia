#!/usr/bin/env bash
# 本地一键跑全部检查，与 CI 保持一致。
set -euo pipefail

echo "== ruff check =="
ruff check .

echo "== ruff format --check =="
ruff format --check .

echo "== mypy =="
mypy src/prosodia

echo "== pytest =="
pytest --cov=prosodia --cov-report=term-missing

echo "全部检查通过 ✅"
