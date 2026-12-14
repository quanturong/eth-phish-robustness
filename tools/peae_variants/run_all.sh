#!/usr/bin/env bash
# Chay 3 bien the PEAE: train 3 seed (tuan tu, tu thu lai neu crash), roi tan cong chay nen.
cd "$(dirname "$0")/../.."   # chay tu goc repo; R = thu muc du lieu/ket qua (mac dinh E:/EthereumPhishingDetection)
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 PYTHONPATH=.
R=${R:-E:/EthereumPhishingDetection}
O=$R/peae_variants
PKL=$R/dataset/EthPhishGraph-2026/ethphishgraph2026_stage9_k2/ego_graph_k2_dataset.pkl
BASE=$R/dataset/EthPhishGraph-2026
for v in no_rt clip meanpool; do
  out=$O/peae_$v; mkdir -p $out
  for try in 1 2 3; do
    [ -f $out/results_peae_$v.json ] && break
    echo "$(date '+%d/%m %H:%M') train $v try $try"
    python peae_variants.py train --variant $v --pkl $PKL --out $out > $out/train_try$try.log 2>&1
    echo "  exit $?"
  done
  [ -f $out/results_peae_$v.json ] || { echo "  $v TRAIN THAT BAI"; continue; }
  ( for try in 1 2 3; do
      OMP_NUM_THREADS=4 python peae_variants.py attack --variant $v --stage5_dir $out --base_dir $BASE >> $out/attack.log 2>&1
      n=$(ls $out/stage6/*.json 2>/dev/null | wc -l); [ "$n" -ge 6 ] && break
    done
    echo "$(date '+%d/%m %H:%M') attack $v xong ($(ls $out/stage6/*.json 2>/dev/null | wc -l)/6 file)" ) &
done
wait
echo "$(date '+%d/%m %H:%M') XONG"
