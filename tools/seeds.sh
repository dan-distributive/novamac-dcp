#!/bin/bash
# @file    seeds.sh
#          Per-seed parity on the T4: for each (data seed, sampler seed), record Python's full run, check the
#          orchestration by replay, then run the whole sample on jax-js WebGPU and compare the final state.
#          Usage: SIZE=32 bash tools/seeds.sh 1 2 3 ...     (writes notes/seeds-<size>.txt)
# @author  Dan Desjardins, with Claude
# @date    2026-12-07
cd ~/novamac-dcp
SIZE=${SIZE:-32}
OUT=notes/seeds-$SIZE.txt
export DAWN_NODE=$HOME/dawn/node_modules/webgpu ACCURATE_MATH=1
for s in "$@"; do
  d=kernels/seed-$SIZE-$s
  rm -rf $d
  start=$(date +%s)
  (cd tools && REPLAY_AT=search NOVAMAC_PROFILE=fast NOVAMAC_SIZE=$SIZE NOVAMAC_SEED=$s NOVAMAC_SAMPLE_SEED=$s \
    ../.venv/bin/python replay.py workload_novamac.py ../$d > ../$d.python.log 2>&1) || { echo "seed $s: python FAILED" >> $OUT; continue; }
  py=$(( $(date +%s) - start ))
  (cd js && node --max-old-space-size=12000 replay.js ../$d > ../$d.replay.log 2>&1) || { echo "seed $s: replay FAILED" >> $OUT; continue; }
  (cd js && /usr/bin/time -v node --max-old-space-size=12000 live.js ../$d webgpu --segment > ../$d.live.log 2>&1) || { echo "seed $s: live FAILED" >> $OUT; continue; }
  echo "seed $s ($SIZE px): python ${py}s | $(grep '^replay:' $d.replay.log) | $(grep '^chunk loop' $d.live.log) | $(grep '^final log density' $d.live.log) | $(grep '^final positions' $d.live.log) | rss $(grep 'Maximum resident' $d.live.log | awk '{print $NF}') kB" >> $OUT
  rm -rf $d/arrays.bin   # keep disk use down; logs and live-webgpu.json stay
done
echo SEEDS-DONE >> $OUT
