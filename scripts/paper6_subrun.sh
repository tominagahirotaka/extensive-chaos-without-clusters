#!/bin/bash
# Paper 6, 2026-11-28: one cluster-subspace stability run: start state on the subspace of partition $2 (comma list) of N = $1
# elements, seed $3, then scripts/paper6_life2.py for $4 time units (default 1e5). With ROBUST=1, the end state is then
# tested by scripts/paper6_endrobust.py (1e-10 displacement, 5e4) -> analysis/paper6_life2/robust_sub_N$1_<part>_s$3.json.
cd "$(dirname "$0")/.."
PY=${PY:-python3}
p=${2//,/-}
f=analysis/paper6_life2/init/N$1_${p}_s$3.json
$PY scripts/paper6_subspace_init.py --part $2 --seed $3 --out $f && \
  $PY scripts/paper6_life2.py --N $1 --seed $3 --tmax ${4:-1e5} --init $f --tag sub$p || exit 1
if [ "${ROBUST:-0}" = 1 ]; then
  $PY scripts/paper6_endrobust.py --regular-too --T 5e4 --out analysis/paper6_life2/robust_sub_N$1_${p}_s$3.json \
      analysis/paper6_life2/sub${p}_N$1_s$3.json
fi
