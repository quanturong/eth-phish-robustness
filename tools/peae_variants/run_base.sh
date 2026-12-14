#!/usr/bin/env bash
# Baseline PEAE goc (checkpoint stage5_peae_local) voi 2 ke tan cong moi cua dot 3 + kiem tra tai lap ADAPTIVE seed 42
cd "$(dirname "$0")/../.."   # chay tu goc repo; R = thu muc du lieu/ket qua (mac dinh E:/EthereumPhishingDetection)
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 PYTHONPATH=.
R=${R:-E:/EthereumPhishingDetection}; O=$R/peae_variants/peae_base; B=$R/dataset/EthPhishGraph-2026
log() { echo "$(date '+%d/%m %H:%M') $*"; }
run() { for try in 1 2; do OMP_NUM_THREADS=3 python peae_variants.py attack --variant top3 --stage5_dir $O --base_dir $B "$@" >> $O/attack_$1$2.log 2>&1; done; log "base $* xong"; }
( run --groups adaptive_hv; run --groups adaptive --seeds 42 ) &
( run --groups adaptive_mw ) &
wait; log XONG
