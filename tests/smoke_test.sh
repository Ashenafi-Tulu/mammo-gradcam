#!/usr/bin/env bash
# End-to-end test on fake data (about 3-5 minutes on CPU). Run from the repo root:  bash tests/smoke_test.sh
set -e
T=${1:-/tmp/synth}; rm -rf "$T"
S="size=64 batch_size=16 epochs_head=1 epochs_ft=2 pretrained=false seeds=0 workers=0 n_boot=50"
python -m tests.make_synthetic --out "$T"
python -m src.prepare_cbis  --root "$T/root" --out "$T/cbis_cache" --size 64
python -m src.prepare_local --csv "$T/local_raw.csv" --out "$T/local_cache" --size 64
python -m experiments.exp0_model_selection  --meta "$T/cbis_cache/metadata.csv"  --out "$T/res" --set $S
python -m experiments.exp1_local_adaptation --meta "$T/local_cache/metadata.csv" --out "$T/res" --set $S
python -m experiments.exp3_gradcam          --meta "$T/cbis_cache/metadata.csv"  --out "$T/res" --set size=64
echo "SMOKE TEST PASSED – results in $T/res"
