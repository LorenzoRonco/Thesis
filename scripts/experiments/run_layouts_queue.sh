#!/bin/bash
# Coda: conferma del layout 127 senza flip col seed 43, poi il 94 senza flip (separa layout e specchiamento).
cd "$(dirname "$0")/../.."
SEED=43 RUNS="l127_noflip:landmarks_l127:0.0" scripts/experiments/run_layouts.sh
SEED=42 RUNS="94_noflip:landmarks:0.0" scripts/experiments/run_layouts.sh
