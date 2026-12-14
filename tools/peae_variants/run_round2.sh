#!/usr/bin/env bash
# Dot 2: train tuan tu; tan cong chay o MOT tien trinh nen, tuan tu theo thu tu train xong (tiet kiem RAM).
cd "$(dirname "$0")/../.."   # chay tu goc repo; R = thu muc du lieu/ket qua (mac dinh E:/EthereumPhishingDetection)
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 PYTHONPATH=.
R=${R:-E:/EthereumPhishingDetection}; O=$R/peae_variants
PKL=$R/dataset/EthPhishGraph-2026/ethphishgraph2026_stage9_k2/ego_graph_k2_dataset.pkl
BASE=$R/dataset/EthPhishGraph-2026
ORDER="fresh30 top1 top10 top30 top100 leafprune"
res() { echo $O/peae_$1/results_peae_$1.json; }
dir() { echo $O/peae_$1; }
log() { echo "$(date '+%d/%m %H:%M') $*"; }
(
  for v in $ORDER; do
    out=$(dir $v); mkdir -p $out
    for try in 1 2 3; do
      [ -f $(res $v) ] && break
      log "train $v try $try"
      python peae_variants.py train --variant $v --pkl $PKL --out $out > $out/train_try$try.log 2>&1; echo "  exit $?"
    done
    [ -f $(res $v) ] || log "$v TRAIN THAT BAI"
  done
  log "TRAIN XONG"
) &
for v in $ORDER; do
  while [ ! -f $(res $v) ]; do
    sleep 60
    jobs -r | grep -q . || { [ -f $(res $v) ] || { log "bo qua tan cong $v (khong co model)"; continue 2; }; }
  done
  out=$(dir $v)
  ages="0"; case $v in fresh30|leafprune) ages="0 31";; esac
  for age in $ages; do
    for try in 1 2; do
      OMP_NUM_THREADS=4 python peae_variants.py attack --variant $v --stage5_dir $out --base_dir $BASE --age_days $age >> $out/attack.log 2>&1
    done
  done
  log "attack $v xong ($(ls $out/stage6/*.json 2>/dev/null | wc -l) file)"
done
wait
log "XONG"
