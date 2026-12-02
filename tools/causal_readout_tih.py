"""
Thu nhan qua: TIH lat GATv2 / GraphSAGE qua kenh nao? (--model gatv2 | graphsage)
Hai mo hinh cung readout [mean_pool || max_pool] tren moi node; them can thiep tach rieng mean va max.

GATv2Model: 2 tang GATv2Conv (4 head, tu them self-loop) -> readout [mean_pool || max_pool] tren TOAN BO node.
TIH them b vi gia moi, moi vi 1 canh w_i -> a. Ba kenh co the:
  (K1) dac trung cua chinh vi dich thay doi (in_count, in_value_sum, unique_in_peers, ...);
  (K2) thong diep / attention tu vi gia truyen vao vi dich (va lan sang hang xom qua tang 2);
  (K3) readout: b node gia lam loang mean_pool / doi max_pool cua ca do thi.

Can thiep tren do thi DA bi tan cong (giu nguyen moi thu khac):
  full          : khong can thiep (ASR goc)
  restore_tgt   : dat lai dac trung vi dich ve gia tri sach                 -> tat K1
  cut_edges     : bo canh noi voi vi gia (vi gia thanh node co lap, van vao readout) -> tat K2
  pool_real     : readout chi lay node that (vi gia van gui thong diep)      -> tat K3
  only_K1       : cut_edges + pool_real (chi con dac trung vi dich thay doi)
  only_K2       : restore_tgt + pool_real (chi con thong diep tu vi gia)
  only_K3       : restore_tgt + cut_edges (chi con node gia trong readout)
Them: ty le attention (TB 4 head) ma vi dich danh cho cac vi gia o tang 1 va tang 2.

Chay:
  python tools/causal_gatv2_tih.py --stage5_dir <dir co model_gatv2_seed*.pt + feat_stats.pt> --base_dir <EthPhishGraph-2026>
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
from torch_geometric.nn import global_max_pool, global_mean_pool
from tqdm import tqdm

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import stage9_k2_upgrade as k2                      # noqa: E402
import stage6_adversarial_attacks as s6             # noqa: E402
from stage5_train_baselines import MODELS, to_pyg   # noqa: E402

INTERV = ["full", "restore_tgt", "cut_edges", "pool_real", "only_K1", "only_K2", "only_K3", "mean_real", "max_real"]


@torch.no_grad()
def forward(model, x, ei, pool_mask, want_att=False, tgt=None, fake_mask=None, max_mask=None, act=F.elu):
    """pool_mask: node vao mean_pool; max_mask: node vao max_pool (mac dinh = pool_mask)."""
    att = []
    for conv in model.convs:
        if want_att:
            out, (aei, a) = conv(x, ei, return_attention_weights=True)
            m = aei[1] == tgt                                   # canh di VAO vi dich (gom self-loop)
            a_t = a[m].mean(dim=1)                              # TB cac head
            src = aei[0][m]
            att.append(float(a_t[fake_mask[src]].sum() / a_t.sum()))
            x = act(out)
        else:
            x = act(conv(x, ei))
    max_mask = pool_mask if max_mask is None else max_mask
    g = torch.cat([x[pool_mask].mean(dim=0, keepdim=True), x[max_mask].max(dim=0, keepdim=True).values], dim=1)
    p = float(F.softmax(model.head(g), dim=1)[0, 1])
    return p, att


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage5_dir", required=True)
    ap.add_argument("--base_dir", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--model", default="gatv2", choices=["gatv2", "graphsage"])
    ap.add_argument("--attack", default="TIH")
    ap.add_argument("--budgets", nargs="+", type=int, default=[300, 1200])
    ap.add_argument("--attack_seed", type=int, default=42)
    ap.add_argument("--max_targets", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    s6._set_base(Path(a.base_dir))
    sd = Path(a.stage5_dir)
    stats = torch.load(sd / "feat_stats.pt", map_location="cpu", weights_only=True)
    in_dim = int(stats["node_mean"].numel())
    models = {}
    for s in a.seeds:
        net = MODELS[a.model](in_dim=in_dim)
        net.load_state_dict(torch.load(sd / f"model_{a.model}_seed{s}.pt", map_location="cpu", weights_only=True))
        net.eval(); models[s] = net
    act = F.elu if a.model == "gatv2" else F.relu
    att_on = a.model == "gatv2"

    split = pd.read_csv(k2.SPLIT_CSV)
    t_end = int(split["anchor_ts"].max()) + 10 * 365 * 24 * 3600
    label_of = dict(zip(split["address"].str.lower(), split["label"].astype(int)))
    ph = split[(split["partition"] == "test") & (split["label"] == 1)].reset_index(drop=True)
    if a.max_targets:
        ph = ph.sample(n=min(a.max_targets, len(ph)), random_state=0).reset_index(drop=True)
    print(f"Vi phishing test: {len(ph)} | tan cong {a.attack} | ngan sach {a.budgets}")

    rec = {s: {b: {k: [] for k in INTERV + ["att1", "att2"]} for b in a.budgets} for s in a.seeds}
    n_elig = {s: 0 for s in a.seeds}
    t0 = time.time()
    for _, row in tqdm(ph.iterrows(), total=len(ph), unit="vi"):
        addr = row["address"].lower()
        c = s6.TargetCache(addr, 1, t_end, label_of)
        g0 = s6.build_graph(c)
        if g0 is None:
            continue
        d0 = to_pyg(g0, stats)
        x_tgt_clean = d0.x[g0["target_idx"]].clone()
        p0 = {s: forward(m, d0.x, d0.edge_index, torch.ones(d0.num_nodes, dtype=torch.bool), act=act)[0] for s, m in models.items()}
        elig = [s for s in a.seeds if p0[s] >= 0.5]
        if not elig:
            continue
        for s in elig:
            n_elig[s] += 1
        for b in a.budgets:
            units = b // s6.TXS_PER_UNIT[a.attack]
            new, wal = s6.ATTACKS[a.attack](c.txs, addr, units, s6._atk_rng(a.attack_seed, addr, s6.ATTACK_IDS[a.attack], units), c.pool)
            g1 = s6.build_graph(c, new)
            d1 = to_pyg(g1, stats)
            t = int(g1["target_idx"])
            fake = torch.tensor([ad in wal for ad in g1["addresses"]], dtype=torch.bool)
            real = ~fake
            keep = ~(fake[d1.edge_index[0]] | fake[d1.edge_index[1]])
            ei_full, ei_cut = d1.edge_index, d1.edge_index[:, keep]
            x_att = d1.x
            x_rst = d1.x.clone(); x_rst[t] = x_tgt_clean
            allm = torch.ones(d1.num_nodes, dtype=torch.bool)
            cfg = {"full": (x_att, ei_full, allm), "restore_tgt": (x_rst, ei_full, allm),
                   "cut_edges": (x_att, ei_cut, allm), "pool_real": (x_att, ei_full, real),
                   "only_K1": (x_att, ei_cut, real), "only_K2": (x_rst, ei_full, real),
                   "only_K3": (x_rst, ei_cut, allm),
                   "mean_real": (x_att, ei_full, real, allm), "max_real": (x_att, ei_full, allm, real)}
            for s in elig:
                m = models[s]
                for k, cf in cfg.items():
                    x, ei, pm = cf[:3]
                    mx = cf[3] if len(cf) > 3 else None
                    if k == "full" and att_on:
                        p, att = forward(m, x, ei, pm, want_att=True, tgt=t, fake_mask=fake, act=act)
                        rec[s][b]["att1"].append(att[0]); rec[s][b]["att2"].append(att[1])
                    else:
                        p, _ = forward(m, x, ei, pm, max_mask=mx, act=act)
                    rec[s][b][k].append(p)
    print(f"\nThoi gian: {(time.time() - t0) / 60:.1f} phut | vi du dieu kien: {n_elig}")

    res = {"model": a.model, "attack": a.attack, "budgets": a.budgets, "n_eligible": n_elig, "per_seed": {}, "mean": {}}
    for s in a.seeds:
        res["per_seed"][s] = {}
        for b in a.budgets:
            r = rec[s][b]
            res["per_seed"][s][b] = {k: float(np.mean(np.array(r[k]) < 0.5)) for k in INTERV}
            res["per_seed"][s][b].update({"att_fake_l1": float(np.mean(r["att1"])) if r["att1"] else float("nan"),
                                          "att_fake_l2": float(np.mean(r["att2"])) if r["att2"] else float("nan")})
    for b in a.budgets:
        res["mean"][b] = {k: float(np.mean([res["per_seed"][s][b][k] for s in a.seeds])) for k in INTERV + ["att_fake_l1", "att_fake_l2"]}
        res["mean"][b].update({k + "_std": float(np.std([res["per_seed"][s][b][k] for s in a.seeds])) for k in INTERV})
    Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")

    for b in a.budgets:
        mm = res["mean"][b]
        print(f"\n{a.attack} @ {b} giao dich (TB {len(a.seeds)} seed)")
        for k in INTERV:
            print(f"  {k:12s} ASR {100 * mm[k]:5.1f}% ± {100 * mm[k + '_std']:.1f}")
        print(f"  attention cua vi dich danh cho vi gia: tang 1 {100 * mm['att_fake_l1']:.1f}% | tang 2 {100 * mm['att_fake_l2']:.1f}%")
    print(f"\nSaved -> {a.out}")


if __name__ == "__main__":
    main()
