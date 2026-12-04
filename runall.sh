#!/bin/bash
cd "$(dirname "$0")"
B=runs
for run in 2025.11.02102511_portfolio_3x 2025.11.02040558_portfolio_3x; do
  for end in 2025-11-02T01:00:00 2026-01-31T01:00:00 2026-05-01T01:00:00 2026-07-30T01:00:00 2026-10-28T01:00:00; do
    FUNDING=okx nice -n 10 python -I rescore.py $B/$run $end out/${run%%_*}_${end%%T*}.json > logs/${run%%_*}_${end%%T*}.log 2>&1 &
  done
  wait
done
echo ALLDONE
