#!/bin/bash
# Runs parity.js on every kernel in a dump directory; one summary line per kernel.
# Usage: ./parity-all.sh <kernel dir> <device> [extra parity.js args]
dir=$1; dev=$2; shift 2
for f in "$dir"/*.ref.json; do
  k=$(basename "$f" .ref.json)
  out=$(node --max-old-space-size=12000 parity.js "$dir" "$k" "$dev" --reps 2 "$@" 2>&1)
  echo "$out" | python3 -c "
import sys, json
t = sys.stdin.read()
try:
    d = json.loads(t[t.index('{'):])
    worst = max([r.get('jsVsJax32', 0) for r in d['report']] + [0])
    ints = sum(r.get('mismatches', 0) for r in d['report'])
    nf = sum(r.get('nonfiniteMismatch', 0) for r in d['report'])
    print(f\"{d['kernel']:<42} ok   worstRel {worst:.1e}  intMismatch {ints}  nonfinite {nf}  ms {d['callMs']}\")
except Exception:
    lines = [l for l in t.splitlines() if l.strip() and not l.startswith('    at')]
    print(f'$k'.ljust(42), 'FAIL', (lines[-1] if lines else t)[:150])
"
done
