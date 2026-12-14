#!/usr/bin/env bash
# ADAPTIVE-STC gia tri lon (HV) tren moi bien the dot 3 de so truong hop xau nhat cong bang (PEAE goc: 98,2%)
cd "$(dirname "$0")/../.."   # chay tu goc repo; R = thu muc du lieu/ket qua (mac dinh E:/EthereumPhishingDetection)
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 PYTHONPATH=.
R=${R:-E:/EthereumPhishingDetection}; O=$R/peae_variants; B=$R/dataset/EthPhishGraph-2026
ENS="--peae_dir $R/stage5_peae_local --gat_dir $B/ethphishgraph2026_stage5_baselines_k2 --out $O/ensemble"
log() { echo "$(date '+%d/%m %H:%M') $*"; }
atk() { v=$1; shift; for try in 1 2; do OMP_NUM_THREADS=3 python peae_variants.py attack --variant $v --stage5_dir $O/peae_$v --base_dir $B --groups adaptive_hv "$@" >> $O/peae_$v/attack_hv.log 2>&1; done; log "hv $v $* xong"; }
( for try in 1 2; do OMP_NUM_THREADS=3 python peae_variants.py ensemble_attack $ENS --base_dir $B --groups adaptive_hv >> $O/ensemble/attack_hv.log 2>&1; done; log "hv ensemble xong"
  atk early7; atk early7 --squeeze_days 7 ) &
( atk feat_aug; atk rt_count ) &
wait; log XONG
