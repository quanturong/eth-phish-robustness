# Script chạy biến thể PEAE-GNN

Code biến thể nằm ở `peae_variants.py` (gốc repo). Cách dùng lệnh `train` / `attack`: mục *Biến thể PEAE-GNN* trong `README.md` ở gốc repo.

Biến môi trường:
- `R`: thư mục dữ liệu/kết quả, mặc định `E:/EthereumPhishingDetection`. Thư mục này chứa `dataset/EthPhishGraph-2026/`, `stage5_peae_local/` và là nơi ghi `peae_variants/`.

| File | Việc |
|---|---|
| `run_all.sh` | Đợt 1: `no_rt`, `clip`, `meanpool` (train 3 seed + tấn công) |
| `run_meanpool.sh` | Train lại `meanpool` (bản có BatchNorm) và tấn công |
| `run_round2.sh` | Đợt 2: `top1/10/30/100`, `fresh30`, `leafprune`; thêm kẻ tấn công nuôi ví 31 ngày |
| `run_round3.sh` | Đợt 3: ensemble OR (PEAE + GATv2), `feat_aug`, `early7` (+ `--squeeze_days 7`), `rt_count`, `dust`, kèm kẻ tấn công thích nghi |
| `run_base.sh` | PEAE gốc (biến thể `top3` nạp checkpoint `stage5_peae_local`) với ADAPTIVE-HV, ADAPTIVE-MW; kiểm tra tái lập ADAPTIVE seed 42 |
| `run_hv.sh` | ADAPTIVE-HV trên mọi biến thể đợt 3 |

Các script `run_*.sh` bỏ qua file kết quả đã có, nên bị ngắt có thể chạy lại.
