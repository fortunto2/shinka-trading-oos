#!/bin/bash
cd "$(dirname "$0")"
B=runs; R=2025.11.02040558_portfolio_3x; OLD=$PWD/evaluator/547b7f8
for end in 2025-11-02T01:00:00 2026-01-31T01:00:00 2026-05-01T01:00:00 2026-07-30T01:00:00 2026-10-28T01:00:00; do
  EVAL_DIR=$OLD FUNDING=okx nice -n 10 python -I rescore.py $B/$R $end out_r2old/2025.11.02040558_${end%%T*}.json > logs/r2old_${end%%T*}.log 2>&1 &
done
for F in binance none; do
  FUNDING=$F nice -n 10 python -I rescore.py $B/2025.11.02102511_portfolio_3x 2025-11-02T01:00:00 out/pert_${F}_2025.11.02102511.json > logs/pert_${F}_r1.log 2>&1 &
  EVAL_DIR=$OLD FUNDING=$F nice -n 10 python -I rescore.py $B/$R 2025-11-02T01:00:00 out_r2old/pert_${F}_2025.11.02040558.json > logs/pert_${F}_r2.log 2>&1 &
done
wait; echo ALLDONE
