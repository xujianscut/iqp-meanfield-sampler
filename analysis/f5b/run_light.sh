#!/bin/bash
# IQP-only training of genomic windows, individual split, 5 seeds in parallel. Args: n
cd "$(dirname "$0")/.."
n=$1; tag=_w2_lr0.003_it10000
for s in 0 1 2 3 4; do
  [ -f f5b/genomic_n${n}_s${s}${tag}_ind.json ] && continue
  LIGHT=1 SPLIT=ind XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" ../env/bin/python f5b_genomic.py $n $s 2 0.003 10000 > f5b/glog_n${n}_s${s}${tag}_ind.txt 2>&1 &
done
wait; touch f5b/gdone_n${n}${tag}_ind
