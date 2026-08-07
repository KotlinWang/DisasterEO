#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: bash train_disastereo.sh <config.yaml>" >&2
  exit 2
fi

python script/train_disastereo.py --config "$1"
