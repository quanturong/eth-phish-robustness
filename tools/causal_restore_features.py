"""
Thu nhan qua (RQ2): ADAPTIVE-STC-LV lat PEAE-GNN qua dac trung nao cua chinh vi?

Voi moi vi phishing mo hinh bat DUNG luc sach:
  1. Dung do thi bi ADAPTIVE-STC-LV tan cong o ngan sach b (30/120/600 tx), cung seed tan cong voi Stage 6/7.
  2. Khoi phuc MOT nhom dac trung cua node muc tieu ve gia tri luc sach (trong khong gian dac trung da Min-Max cua bai).
     Node va canh gia van giu nguyen -> tach anh huong qua dac trung chinh vi khoi anh huong qua cau truc.
  3. Do ASR con lai = % vi van bi lat (P(phishing) < 0.5).
Neu khoi phuc nhom X lam ASR giam manh -> tan cong lat mo hinh chu yeu qua X.

Chay:
  python tools/causal_restore_features.py --stage5_dir <dir co model_peae_paper_seed*.pt> --base_dir <EthPhishGraph-2026>
  python tools/causal_restore_features.py ... --max_targets 50     # thu nhanh
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch
from tqdm import tqdm

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).parent.parent))
import stage9_k2_upgrade as k2
import stage6_adversarial_attacks as s6
from stage5_train_baselines import MODELS, to_pyg

ATTACK = "ADAPTIVE-STC-LV"
GROUPS = {   # cung cach chia cot nhu diag_peae_features.py
    "MT": [14, 15],
    "AFTS": list(range(18, 24)),
    "RT": [16, 17],
    "Din, Dout": [0, 1],
    "AFTO, AFTI": list(range(2, 14)),
    "Ca 24 dac trung": list(range(24)),
}


def target_index(d):
    return int(d.target_mask.nonzero()[0])


@torch.no_grad()
def predict(model, ds, device, bs=16):
    out = []
    for i in range(0, len(ds), bs):
        b = Batch.from_data_list(ds[i:i + bs]).to(device)
        out.append(F.softmax(model(b), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage5_dir", required=True)
    ap.add_argument("--base_dir", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--budgets", nargs="+", type=int, default=[5, 20, 100], help="don vi ngan sach (x6 = so tx)")
    ap.add_argument("--attack_seed", type=int, default=42)
    ap.add_argument("--max_targets", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    s6._set_base(Path(a.base_dir))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sdir = Path(a.stage5_dir)
    stats = torch.load(sdir / "feat_stats.pt", map_location="cpu", weights_only=True)
    assert "peae_min" in stats, "feat_stats.pt khong phai cua peae_paper"
    models = {}
    for s in a.seeds:
        net = MODELS["peae_paper"](in_dim=24).to(device)
        net.load_state_dict(torch.load(sdir / f"model_peae_paper_seed{s}.pt", map_location=device, weights_only=True))
        net.eval()
        models[s] = net

    split = pd.read_csv(k2.SPLIT_CSV)
    t_end = int(split["anchor_ts"].max()) + 10 * 365 * 24 * 3600
    label_of = dict(zip(split["address"].str.lower(), split["label"].astype(int)))
    ph = split[(split["partition"] == "test") & (split["label"] == 1)].reset_index(drop=True)
    if a.max_targets:
        ph = ph.head(a.max_targets)
    print(f"Device {device} | {len(ph)} vi phishing test | seeds {a.seeds} | budgets {a.budgets} (x{s6.TXS_PER_UNIT[ATTACK]} tx)")

    # Dung do thi 1 lan (tan cong khong phu thuoc mo hinh), roi cham bang tung seed
    names = ["Khong khoi phuc"] + list(GROUPS)
    acc = {s: {b: {n: [] for n in names} for b in a.budgets} for s in a.seeds}
    n_elig = {s: 0 for s in a.seeds}
    t0 = time.time()
    for _, row in tqdm(ph.iterrows(), total=len(ph), unit="vi"):
        addr = row["address"].lower()
        c = s6.TargetCache(addr, 1, t_end, label_of)
        g0 = s6.build_graph(c)
        if g0 is None:
            continue
        d0 = to_pyg(g0, stats)
        x0t = d0.x[target_index(d0)].clone()
        p0 = {s: float(predict(m, [d0], device)[0]) for s, m in models.items()}
        elig = [s for s in a.seeds if p0[s] >= 0.5]
        if not elig:
            continue
        for s in elig:
            n_elig[s] += 1
        for b in a.budgets:
            rng = s6._atk_rng(a.attack_seed, addr, s6.ATTACK_IDS[ATTACK], b)
            new, _ = s6.ATTACKS[ATTACK](c.txs, addr, b, rng, c.pool)
            ga = s6.build_graph(c, new) or g0
            da = to_pyg(ga, stats)
            t = target_index(da)
            variants = [da]
            for cols in GROUPS.values():
                dv = da.clone()
                dv.x = da.x.clone()
                dv.x[t, cols] = x0t[cols]
                variants.append(dv)
            for s in elig:
                ps = predict(models[s], variants, device)
                for n, p in zip(names, ps):
                    acc[s][b][n].append(bool(p < 0.5))
    print(f"\nThoi gian: {(time.time() - t0) / 60:.1f} phut | du dieu kien theo seed: {n_elig}")

    per_seed = {s: {"n_eligible": n_elig[s], "asr": {str(b * s6.TXS_PER_UNIT[ATTACK]): {n: float(np.mean(v)) for n, v in acc[s][b].items()}
                                                     for b in a.budgets}} for s in a.seeds}
    agg = {}
    for b in a.budgets:
        key = str(b * s6.TXS_PER_UNIT[ATTACK])
        agg[key] = {n: {"mean": float(np.mean([per_seed[s]["asr"][key][n] for s in a.seeds])),
                        "std": float(np.std([per_seed[s]["asr"][key][n] for s in a.seeds]))} for n in names}
    res = {"attack": ATTACK, "stage5_dir": str(sdir), "attack_seed": a.attack_seed, "groups": GROUPS,
           "per_seed": per_seed, "agg": agg}
    out = Path(a.out) if a.out else sdir / "causal_restore_features.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n ASR con lai sau khi khoi phuc (TB ± std {len(a.seeds)} seed), {ATTACK}")
    print(f"{'Nhom khoi phuc':<20s}" + "".join(f"{k + ' tx':>18s}" for k in agg))
    for n in names:
        print(f"{n:<20s}" + "".join(f"{100 * agg[k][n]['mean']:>11.1f} ± {100 * agg[k][n]['std']:<4.1f}" for k in agg))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
