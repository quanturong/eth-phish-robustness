#!/usr/bin/env bash
# Dot 3 (D, A, B, C + ensemble E). Train tuan tu; 2 tien trinh tan cong song song.
cd "$(dirname "$0")/../.."   # chay tu goc repo; R = thu muc du lieu/ket qua (mac dinh E:/EthereumPhishingDetection)
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 PYTHONPATH=.
R=${R:-E:/EthereumPhishingDetection}; O=$R/peae_variants; B=$R/dataset/EthPhishGraph-2026
PKL=$B/ethphishgraph2026_stage9_k2/ego_graph_k2_dataset.pkl
ENS="--peae_dir $R/stage5_peae_local --gat_dir $B/ethphishgraph2026_stage5_baselines_k2 --out $O/ensemble"
log() { echo "$(date '+%d/%m %H:%M') $*"; }
res() { echo $O/peae_$1/results_peae_$1.json; }
mkdir -p $O/ensemble
[ -f $O/ensemble/results_ensemble_clean.json ] || { log "ensemble clean"; python peae_variants.py ensemble_clean $ENS --pkl $PKL > $O/ensemble/clean.log 2>&1; log "  exit $?"; }

( for v in feat_aug early7 rt_count dust; do
    out=$O/peae_$v; mkdir -p $out
    for try in 1 2 3; do
      [ -f $(res $v) ] && break
      log "train $v try $try"
      python peae_variants.py train --variant $v --pkl $PKL --out $out > $out/train_try$try.log 2>&1; log "  exit $?"
    done
  done; log "TRAIN XONG" ) &

waitm() { while [ ! -f $(res $1) ]; do sleep 120; done; }
atk() {  # atk <variant> <groups...> [-- extra args]
  v=$1; shift; waitm $v
  for try in 1 2; do OMP_NUM_THREADS=3 python peae_variants.py attack --variant $v --stage5_dir $O/peae_$v --base_dir $B "$@" >> $O/peae_$v/attack.log 2>&1; done
  log "attack $v $* xong"
}
( for try in 1 2; do OMP_NUM_THREADS=3 python peae_variants.py ensemble_attack $ENS --base_dir $B >> $O/ensemble/attack.log 2>&1; done
  log "attack ensemble xong"
  atk early7 --groups adaptive toh_tih
  atk early7 --groups adaptive toh_tih --squeeze_days 7
  atk dust --groups adaptive toh_tih adaptive_hv ) &
( atk feat_aug --groups adaptive toh_tih stc mwr bph
  atk rt_count --groups adaptive toh_tih adaptive_mw ) &
wait
log "XONG"
