#!/bin/bash
# multi-seed growth runs on Sligo: 4 weights x seeds 1..3, 4 runs at a time with 8 processes each
cd "$(dirname "$0")/../code"
run() { w=$1; s=$2; obj=hybrid; [ "$w" = 0 ] && obj=nse; [ "$w" = 1 ] && obj=lognse
  out=../results/seeds/w${w}_s${s}; mkdir -p ../results/seeds
  [ -f $out/results.json ] && return
  OMP_NUM_THREADS=1 python3 run_synthetic.py $out --data ../data/sligo_hourly.npz --s-ref 50 --q-ref 0.5 --starts 6 \
    --objective $obj --log-weight $w --procs 8 --seed $s > ${out}_log.txt 2>&1; }
export -f run
for s in 1 2 3; do for w in 0 0.3 0.7 1; do echo "$w $s"; done; done | xargs -P 4 -n 2 bash -c 'run "$0" "$1"'
echo ALLDONE
