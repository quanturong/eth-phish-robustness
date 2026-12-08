"""
Bien the PEAE-GNN (peae_paper) - moi bien the chi DOI MOT THANH PHAN so voi ban goc, roi train lai va tan cong lai.

Bien the (--variant):
  no_rt     : bo 2 chieu RT (RT_in, RT_out; cot 16, 17) -> 22 dac trung.
              Thu nhan qua cho thay ADAPTIVE-STC-LV lat PEAE qua RT. Bo RT thi ADAPTIVE con tac dung khong,
              hieu nang sach mat bao nhieu?
  clip      : Min-Max nhu ban goc nhung CAT gia tri ve [0, 1].
              ADAPTIVE day RT xuong ngoai vung gia tri cua tap train; cat chuan hoa co phai cach sua re khong?
  meanpool  : thay readout RTM top-3 bang mean pool tren moi node (nhu GATv2).
              PEAE goc khong bi TIH (ASR 0%); doi sang mean pool co bi TIH nhu GATv2 khong?

Moi thu khac GIU NGUYEN nhu ban goc: du lieu, chia tap, kien truc (2 tang SAGE mean, an 128, self-loop),
Adam lr 1e-3, weight decay 5e-4, trong so lop, early stopping theo Macro-F1 val, tan cong va luoi ngan sach Stage 6.

Lenh:
  # 1) Train (3 seed). Moi bien the mot thu muc --out rieng.
  python peae_variants.py train --variant no_rt --pkl <.../ego_graph_k2_dataset.pkl> --out results/peae_no_rt

  # 2) Tan cong (min_cost, giong Stage 6). Mac dinh ADAPTIVE-STC-LV va TOH/TIH, 3 seed.
  python peae_variants.py attack --variant no_rt --stage5_dir results/peae_no_rt --base_dir <.../EthPhishGraph-2026>

  # Chay thu nhanh truoc (vai phut):
  python peae_variants.py train  --variant no_rt --pkl ... --out results/try_no_rt --seeds 42 --epochs 1 --max_graphs 300
  python peae_variants.py attack --variant no_rt --stage5_dir results/try_no_rt --base_dir ... --seeds 42 --max_targets 20 --groups adaptive
"""
import argparse
import gc
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support, roc_auc_score
from torch_geometric.loader import DataLoader
from torch_geometric.utils import add_self_loops, remove_self_loops

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage5_train_baselines as s5          # noqa: E402

VARIANTS = ("no_rt", "clip", "meanpool",                      # dot 1
            "top1", "top10", "top30", "top100",                # dot 2: quet n cua readout RTM top-n (goc n=3)
            "fresh30", "leafprune",                            # dot 2: loc do thi truoc khi tinh dac trung
            "gatv2_leafprune")                                 # dot 2: cat node la tren GATv2 (kiem tra loi tat node la)
FRESH_DAYS = 30
RT_COLS = (16, 17)                            # RT_in, RT_out trong 24 dac trung (xem s5.peae_features_raw)
KEEP_NO_RT = [c for c in range(s5.PEAE_DIM) if c not in RT_COLS]

# Luoi ngan sach giong run_mincost_all.py (moi nhom quet toi ~1.200 giao dich gia)
GRIDS = {
    "toh_tih":  (["TOH", "TIH"],         [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000, 1200]),
    "bph":      (["BPH-T2P", "BPH-P2T"], [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 400, 500, 600]),
    "mwr":      (["MWR"],                [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 400]),
    "stc":      (["STC"],                [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300]),
    "adaptive": (["ADAPTIVE-STC-LV"],    [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200]),
}


# ── Bien doi do thi (dot 2) ──────────────────────────────────────────────────
def _rebuild(g: dict, keep: np.ndarray):
    """Giu cac node keep (mask bool), bo canh co dau mut bi loai, tinh lai 11 dac trung node giong k2._build_k2_ego."""
    n = len(keep)
    src, dst = g["edge_index"]
    em = keep[src] & keep[dst]
    new_id = -np.ones(n, dtype=np.int64); new_id[keep] = np.arange(int(keep.sum()))
    s2, d2, ea = new_id[src[em]], new_id[dst[em]], g["edge_attr"][em]
    m = int(keep.sum())
    val, ts = ea[:, 0].astype(np.float64), ea[:, 1].astype(np.float64)
    cin, cout = np.bincount(d2, minlength=m).astype(np.float64), np.bincount(s2, minlength=m).astype(np.float64)
    sin, sout = np.bincount(d2, val, minlength=m), np.bincount(s2, val, minlength=m)
    tmin, tmax = np.full(m, np.inf), np.full(m, -np.inf)
    for e in (s2, d2):
        np.minimum.at(tmin, e, ts); np.maximum.at(tmax, e, ts)
    has = np.isfinite(tmin)
    tmin, tmax = np.where(has, tmin, 0.0), np.where(has, tmax, 0.0)
    uin = np.bincount(np.unique(np.stack([d2, s2], 1), axis=0)[:, 0], minlength=m) if len(s2) else np.zeros(m)
    uout = np.bincount(np.unique(np.stack([s2, d2], 1), axis=0)[:, 0], minlength=m) if len(s2) else np.zeros(m)
    with np.errstate(invalid="ignore", divide="ignore"):
        feats = np.stack([cin, cout, sin, sout,
                          np.where(cin > 0, sin / np.maximum(cin, 1), 0.0), np.where(cout > 0, sout / np.maximum(cout, 1), 0.0),
                          tmin, tmax, tmax - tmin, uin, uout], 1).astype(np.float64)
    out = dict(g)
    out.update({"target_idx": int(new_id[int(g["target_idx"])]),
                "addresses": [a for a, k in zip(g["addresses"], keep) if k] if "addresses" in g else None,
                "edge_index": np.stack([s2, d2]).astype(np.int64), "edge_attr": ea,
                "node_features": feats, "n_nodes": m, "n_edges": int(em.sum())})
    return out


def _reachable(n, src, dst, start, keep):
    """Node lien thong (vo huong) voi start, chi di qua node trong keep."""
    adj = [[] for _ in range(n)]
    for a, b in zip(src.tolist(), dst.tolist()):
        if keep[a] and keep[b]:
            adj[a].append(b); adj[b].append(a)
    seen = np.zeros(n, dtype=bool); seen[start] = True; st = [start]
    while st:
        u = st.pop()
        for v in adj[u]:
            if not seen[v]:
                seen[v] = True; st.append(v)
    return seen


def filter_fresh(g: dict, days: int = FRESH_DAYS):
    """Bo doi tac TRUC TIEP cua vi dich ma 'tuoi' luc giao dich dau voi vi dich < days ngay
    (tuoi = ts giao dich dau voi vi dich - ts giao dich som nhat cua doi tac trong do thi).
    Moi tan cong Stage 6 dung vi gia moi tao -> tuoi 0. Sau do bo node khong con lien thong voi vi dich."""
    n = int(g["node_features"].shape[0]); t = int(g["target_idx"])
    src, dst = g["edge_index"]; ts = g["edge_attr"][:, 1].astype(np.float64)
    first = np.full(n, np.inf)
    np.minimum.at(first, src, ts); np.minimum.at(first, dst, ts)
    contact = np.full(n, np.inf)
    m1, m2 = dst == t, src == t
    np.minimum.at(contact, src[m1], ts[m1]); np.minimum.at(contact, dst[m2], ts[m2])
    keep = np.ones(n, dtype=bool)
    nb = np.isfinite(contact); nb[t] = False
    with np.errstate(invalid="ignore"):
        keep[nb & ((contact - first) < days * 86400)] = False
    keep &= _reachable(n, src, dst, t, keep)
    return _rebuild(g, keep) if not keep.all() else g


def prune_leaves(g: dict):
    """Bo doi tac TRUC TIEP cua vi dich ma hang xom DUY NHAT la vi dich (node la quanh vi dich).
    Vi gia cua TOH/TIH dung la loai node nay. (Cat moi node la cua ca do thi se bo 90-96% node vi hau het
    node hop-2 la la, nen chi cat quanh vi dich.)"""
    n = int(g["node_features"].shape[0]); t = int(g["target_idx"])
    src, dst = g["edge_index"]
    a, b = np.minimum(src, dst), np.maximum(src, dst)
    pairs = np.unique(np.stack([a, b], 1)[a != b], axis=0)
    deg = np.bincount(pairs.ravel(), minlength=n) if len(pairs) else np.zeros(n, dtype=np.int64)
    adj_t = np.zeros(n, dtype=bool); adj_t[src[dst == t]] = True; adj_t[dst[src == t]] = True
    keep = ~(adj_t & (deg == 1)); keep[t] = True
    keep &= _reachable(n, src, dst, t, keep)
    return _rebuild(g, keep) if not keep.all() else g


def graph_tf(variant: str):
    if variant == "fresh30":
        return filter_fresh
    if variant.endswith("leafprune"):
        return prune_leaves
    return None


def is_gatv2(variant: str) -> bool:
    return variant.startswith("gatv2")


class PEAETopN(s5.PEAEGNNPaper):
    """Giong PEAEGNNPaper, chi doi n cua readout RTM top-n."""
    TOPN = 3

    def __init__(self, in_dim=s5.PEAE_DIM, **kw):
        super().__init__(in_dim=in_dim, topn=self.TOPN, **kw)


def _topn_cls(n: int):
    return type(f"PEAETop{n}", (PEAETopN,), {"TOPN": n})


# ── Dac trung va mo hinh cua tung bien the ───────────────────────────────────
def to_pyg_variant(g: dict, st: dict, variant: str):
    tf = graph_tf(variant)
    if tf is not None:
        g = tf(g)
    if is_gatv2(variant):
        return s5.to_pyg(g, st)               # 9 dac trung slog + z-score nhu GATv2 goc
    d = s5.to_pyg_peae(g, st)                 # 24 dac trung, Min-Max theo train (giong ban goc)
    if variant == "no_rt":
        d.x = d.x[:, KEEP_NO_RT]
    elif variant == "clip":
        d.x = d.x.clamp(0.0, 1.0)
    return d


class PEAEMeanPool(s5.PEAEGNNPaper):
    """Giong PEAEGNNPaper, chi thay readout RTM top-3 bang mean pool tren moi node cua do thi.

    Them BatchNorm1d sau mean pool: voi Min-Max thuan, do thi K=2 co trung vi ~1.100 node va hau het node gan 0,
    nen vector mean pool chi co do lon ~4e-4 (top-3 ~4e-2). Tin hieu van tach lop (AUC tung chieu toi 0,77) nhung
    qua nho, ban khong BN ket o loss 0,693 va doan moi vi la binh thuong. BN chi chuan hoa thang do, khong them thong tin.
    """
    def __init__(self, in_dim=s5.PEAE_DIM, hid=128, **kw):
        super().__init__(in_dim=in_dim, hid=hid, **kw)
        self.pool_norm = nn.BatchNorm1d(hid)

    def forward(self, data):
        x, ei, batch = data.x, data.edge_index, data.batch
        ei, _ = remove_self_loops(ei)
        ei, _ = add_self_loops(ei, num_nodes=x.size(0))
        for conv in self.convs:
            x = F.relu(conv(x, ei))
        from torch_geometric.nn import global_mean_pool
        return self.head(self.pool_norm(global_mean_pool(x, batch)))


def model_name(variant: str) -> str:
    return variant if is_gatv2(variant) else f"peae_{variant}"


def register(variant: str):
    """Dang ky bien the vao s5.MODELS (s6 dung chung dict nay) de dung lai train_one va run_min_cost."""
    if is_gatv2(variant):
        cls = s5.GATv2Model
    elif variant == "meanpool":
        cls = PEAEMeanPool
    elif variant.startswith("top"):
        cls = _topn_cls(int(variant[3:]))
    else:
        cls = s5.PEAEGNNPaper
    s5.MODELS[model_name(variant)] = cls


@torch.no_grad()
def eval_full(model, ds, device, bs=32):
    model.eval()
    ps, ys = [], []
    for b in DataLoader(ds, batch_size=bs):
        b = b.to(device)
        ps.append(F.softmax(model(b), dim=1)[:, 1].cpu().numpy()); ys.append(b.y.cpu().numpy())
    p, y = np.concatenate(ps), np.concatenate(ys)
    pred = (p >= 0.5).astype(int)
    prec, rec, _, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    return {"macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "rec_phishing": float(rec[1]), "prec_phishing": float(prec[1])}


# ── train ────────────────────────────────────────────────────────────────────
def cmd_train(a):
    register(a.variant)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Bien the: {a.variant} | device: {device} | out: {out}")
    print(f"Nap {a.pkl} ...")
    with open(a.pkl, "rb") as f:
        raw = pickle.load(f)
    if a.max_graphs:
        rng = np.random.default_rng(0)
        for part in ("train", "val", "test"):
            idx = rng.choice(len(raw[part]), size=min(a.max_graphs, len(raw[part])), replace=False)
            raw[part] = [raw[part][i] for i in idx]
    print(f"  train={len(raw['train'])} val={len(raw['val'])} test={len(raw['test'])}")

    tf = graph_tf(a.variant)
    if tf is not None:                                         # loc do thi TRUOC khi tinh thong ke chuan hoa
        t0 = time.time()
        for part in ("train", "val", "test"):
            raw[part] = [tf(g) for g in raw[part]]
        print(f"  da bien doi do thi ({a.variant}) trong {(time.time() - t0) / 60:.1f} phut")
    if is_gatv2(a.variant):
        stats = s5.compute_feature_stats(raw["train"])        # slog + z-score nhu GATv2 goc
    else:
        stats = s5.compute_peae_stats(raw["train"], log=False)  # Min-Max thuan theo train, nhu ban goc
    torch.save(stats, out / "feat_stats.pt")
    (out / "variant.json").write_text(json.dumps({"variant": a.variant, "model": model_name(a.variant)}), encoding="utf-8")

    ds = {}
    for part in ("train", "val", "test"):
        ds[part] = [to_pyg_variant(g, stats, a.variant) for g in raw[part]]
        raw[part] = None; gc.collect()
    del raw; gc.collect()
    in_dim = ds["train"][0].x.size(1)
    print(f"  so dac trung dau vao: {in_dim}")

    if is_gatv2(a.variant) and not a.keep_hparams:
        a.bs, a.epochs = 64, 100                               # giong lan train GATv2 goc (stage5 mac dinh)
        print("  GATv2: bs 64, toi da 100 epoch (giong ban goc)")
    res = {}
    for s in a.seeds:
        print(f"\n--- seed {s} ---")
        r = s5.train_one(model_name(a.variant), ds["train"], ds["val"], ds["test"], in_dim,
                         epochs=a.epochs, lr=a.lr, bs=a.bs, patience=a.patience, device=device, seed=s)
        state = r.pop("best_state")
        torch.save(state, out / f"model_{model_name(a.variant)}_seed{s}.pt")
        m = s5.MODELS[model_name(a.variant)](in_dim=in_dim).to(device); m.load_state_dict(state)
        r["test_full"] = eval_full(m, ds["test"], device)
        r.pop("history", None)
        res[s] = r
        print(f"  -> test: {json.dumps({k: round(v, 4) for k, v in r['test_full'].items()})}")
    agg = {k: {"mean": float(np.mean([res[s]["test_full"][k] for s in a.seeds])),
               "std": float(np.std([res[s]["test_full"][k] for s in a.seeds]))} for k in res[a.seeds[0]]["test_full"]}
    js = {"variant": a.variant, "in_dim": in_dim, "agg": agg,
          "per_seed": {s: {"best_epoch": r["best_epoch"], "best_val_f1": r["best_val_f1"], "test": r["test_full"]} for s, r in res.items()}}
    (out / f"results_{model_name(a.variant)}.json").write_text(json.dumps(js, indent=2), encoding="utf-8")
    print("\nTong hop (TB ± do lech chuan):")
    for k, v in agg.items():
        print(f"  {k:14s} {v['mean']:.4f} ± {v['std']:.4f}")
    print(f"Saved -> {out / f'results_{model_name(a.variant)}.json'}")


def _wrap_aging(s6, age_days: int):
    """Boc moi tan cong: voi moi vi gia w, them 1 giao dich tu mot vi nap tien (cung moi) vao w, dat truoc
    giao dich dau tien cua w age_days + 1 ngay. Chi phi them: 1 giao dich / vi gia (da tinh vao min_txs)
    va thoi gian cho age_days ngay. Bo kiem tra so giao dich cua s6 se dem cac giao dich nay la 'khong hop le';
    con so do chi de tham khao."""
    def wrap(fn):
        def f(raw, target, b, rng, pool, **kw):
            new, wal = fn(raw, target, b, rng, pool, **kw)
            first = {}
            for t in new:
                for w in (t["from"], t["to"]):
                    if w in wal:
                        first[w] = min(first.get(w, 1 << 62), int(t["timeStamp"]))
            extra = []
            for i, w in enumerate(sorted(first)):
                funder = s6._fake_wallet(target + "::fund", i)
                extra.append(s6._mk_tx(funder, w, int(1e15), first[w] - (age_days + 1) * 86400, s6._gp(rng, pool)))
            return extra + new, wal
        return f
    for k in list(s6.ATTACKS):
        s6.ATTACKS[k] = wrap(s6.ATTACKS[k])


# ── attack (min_cost, dung lai Stage 6) ─────────────────────────────────────
def cmd_attack(a):
    register(a.variant)
    import pandas as pd
    import stage6_adversarial_attacks as s6
    import stage9_k2_upgrade as k2

    s6._set_base(Path(a.base_dir))
    s6.to_pyg = lambda g, st: to_pyg_variant(g, st, a.variant)   # predict_graphs cua s6 dung ham nay
    sd = Path(a.stage5_dir)
    out = Path(a.out or sd / "stage6"); out.mkdir(parents=True, exist_ok=True)
    s6.STAGE6_DIR = out
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stats = torch.load(sd / "feat_stats.pt", map_location="cpu", weights_only=True)
    if is_gatv2(a.variant):
        in_dim = int(stats["node_mean"].numel())
    else:
        in_dim = len(KEEP_NO_RT) if a.variant == "no_rt" else s5.PEAE_DIM
    if a.age_days:                                             # ke tan cong biet phong thu: "nuoi" vi gia truoc
        _wrap_aging(s6, a.age_days)
        print(f"Ke tan cong nuoi vi: moi vi gia nhan 1 giao dich nap tien {a.age_days} ngay truoc lan dau dung")

    split = pd.read_csv(k2.SPLIT_CSV)
    t_end = int(split["anchor_ts"].max()) + 10 * 365 * 24 * 3600
    label_of = dict(zip(split["address"].str.lower(), split["label"].astype(int)))
    test = split[split["partition"] == "test"].reset_index(drop=True)
    if a.max_targets:
        test = test.sample(n=min(a.max_targets, len(test)), random_state=0).reset_index(drop=True)

    for s in a.seeds:
        model = s5.MODELS[model_name(a.variant)](in_dim=in_dim).to(device)
        model.load_state_dict(torch.load(sd / f"model_{model_name(a.variant)}_seed{s}.pt", map_location=device, weights_only=True))
        model.eval()
        for grp in a.groups:
            attacks, budgets = GRIDS[grp]
            tag = f"{grp}{('_aged' + str(a.age_days)) if a.age_days else ''}{('_' + a.tag) if a.tag else ''}"
            f_out = out / f"results_{model_name(a.variant)}_seed{s}_mincost_{tag}.json"
            if f_out.exists() and not a.force:
                print(f"Da co {f_out.name}, bo qua (dung --force de chay lai)"); continue
            print(f"\n=== {model_name(a.variant)} seed {s} | nhom {grp}: {attacks} ===")
            ns = argparse.Namespace(model=model_name(a.variant), ckpt_seed=s, budgets=budgets, attacks=attacks,
                                    seed=a.attack_seed, tag=tag, shard=None, greedy_cands=4)
            t0 = time.time()
            s6.run_min_cost(ns, model, stats, device, test, label_of, t_end)
            print(f"  ({(time.time() - t0) / 60:.1f} phut)")


def main():
    ap = argparse.ArgumentParser(description="Bien the PEAE-GNN: train va tan cong lai")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--variant", choices=VARIANTS, required=True)
    t.add_argument("--pkl", required=True, help="ego_graph_k2_dataset.pkl")
    t.add_argument("--out", required=True, help="thu muc RIENG cho bien the")
    t.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    t.add_argument("--epochs", type=int, default=64)
    t.add_argument("--patience", type=int, default=15)
    t.add_argument("--bs", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--max_graphs", type=int, default=0, help="chi de chay thu: lay N do thi moi tap")
    t.add_argument("--keep_hparams", action="store_true", help="GATv2: khong doi bs/epochs ve gia tri cua ban goc")
    k = sub.add_parser("attack")
    k.add_argument("--variant", choices=VARIANTS, required=True)
    k.add_argument("--stage5_dir", required=True, help="thu muc --out cua buoc train")
    k.add_argument("--base_dir", required=True, help="thu muc EthPhishGraph-2026")
    k.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    k.add_argument("--groups", nargs="+", default=["adaptive", "toh_tih"], choices=list(GRIDS))
    k.add_argument("--attack_seed", type=int, default=42)
    k.add_argument("--max_targets", type=int, default=0, help="chi de chay thu")
    k.add_argument("--out", default=None, help="mac dinh <stage5_dir>/stage6")
    k.add_argument("--tag", default="")
    k.add_argument("--force", action="store_true")
    k.add_argument("--age_days", type=int, default=0,
                   help="ke tan cong 'nuoi' vi gia: them 1 tx nap tien truoc N ngay (de vuot fresh30 dung 31)")
    a = ap.parse_args()
    cmd_train(a) if a.cmd == "train" else cmd_attack(a)


if __name__ == "__main__":
    main()
