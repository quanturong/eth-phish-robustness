# Hướng dẫn chạy thí nghiệm biến thể PEAE-GNN

Mục đích: kiểm tra lỗ hổng của PEAE-GNN (`peae_paper`) đến từ thành phần nào. Mỗi biến thể chỉ đổi **một** thành phần, train lại từ đầu và tấn công lại bằng đúng quy trình Stage 6.

| Biến thể | Đổi gì | Câu hỏi |
|---|---|---|
| `no_rt` | bỏ 2 chiều RT (RT_in, RT_out), còn 22 đặc trưng | Thử nghiệm nhân quả cho thấy ADAPTIVE-STC-LV lật PEAE qua RT. Bỏ RT thì ADAPTIVE còn tác dụng không, hiệu năng sạch mất bao nhiêu? |
| `clip` | chuẩn hóa Min-Max rồi cắt về [0, 1] | ADAPTIVE đẩy RT ra ngoài vùng giá trị của tập train. Cắt chuẩn hóa có chặn được không? |
| `meanpool` | readout top-3 → mean pool trên mọi node | PEAE gốc không bị TIH (ASR 0%). Đổi sang mean pool (như GATv2) có bị TIH không? |

Mọi thứ khác giữ nguyên như bản gốc: dữ liệu, chia tập theo thời gian, kiến trúc (2 tầng SAGE mean, ẩn 128, self-loop), Adam lr 0,001, weight decay 0,0005, batch 32, tối đa 64 epoch, patience 15, trọng số lớp, seed 42/43/44, seed tấn công 42, ngưỡng 0,5, lưới ngân sách Stage 6 (tối đa 1.200 giao dịch).

## 1. Môi trường

- Python 3.11+ (đã chạy với 3.13), RAM **tối thiểu 8 GB** (nạp file pkl 4,4 GB, dùng khoảng 6,5 GB khi train). Không cần GPU.
- Cài thư viện: `pip install -r requirements.txt` (đã chạy với torch 2.11 CPU, torch_geometric 2.8, scikit-learn 1.8, numpy 2.2, pandas 3.0).
- Windows: đặt `PYTHONIOENCODING=utf-8`. Chạy mọi lệnh từ thư mục gốc repo.

## 2. Dữ liệu

Tải từ Hugging Face: https://huggingface.co/datasets/quanturong/EthPhishGraph-2026 (khoảng 8 GB). Sau khi giải nén cần có cấu trúc:

```
EthPhishGraph-2026/
├── ethphishgraph2026_stage3_dataset/
│   ├── temporal_split.csv
│   ├── temporal_split_meta.json
│   └── normal_hop1_txs/
├── ethphishgraph2026_stage2_normal_crawl/hop1_txs/
└── ethphishgraph2026_stage9_k2/
    ├── ego_graph_k2_dataset.pkl      (dùng để train)
    └── hop2_neighbor_txs/            (dùng để dựng lại đồ thị khi tấn công)
```

Dưới đây `DATA` là đường dẫn tới thư mục `EthPhishGraph-2026`.

## 3. Chạy thử (khoảng 10 phút, nên làm trước)

```bash
python peae_variants.py train  --variant no_rt --pkl DATA/ethphishgraph2026_stage9_k2/ego_graph_k2_dataset.pkl \
       --out results/try_no_rt --seeds 42 --epochs 1 --max_graphs 200
python peae_variants.py attack --variant no_rt --stage5_dir results/try_no_rt --base_dir DATA \
       --seeds 42 --max_targets 15 --groups adaptive
```

Chạy được hết, không lỗi là đủ. Số liệu của lần chạy thử không có ý nghĩa.

## 4. Chạy thật

Với mỗi biến thể `V` trong `no_rt`, `clip`, `meanpool`:

```bash
# Bước 1: train 3 seed
python peae_variants.py train  --variant V --pkl DATA/ethphishgraph2026_stage9_k2/ego_graph_k2_dataset.pkl --out results/peae_V

# Bước 2: tấn công min_cost, 3 seed, ADAPTIVE-STC-LV và TOH/TIH
python peae_variants.py attack --variant V --stage5_dir results/peae_V --base_dir DATA
```

- Muốn thêm các tấn công còn lại: `--groups adaptive toh_tih bph mwr stc`.
- Bước tấn công đã chạy xong file nào thì lần sau tự bỏ qua file đó, nên bị ngắt có thể chạy lại.
- Thời gian dự kiến (CPU 12 luồng): train khoảng 1–2 phút/epoch, tức 1–2 giờ/seed. Tấn công ADAPTIVE khoảng 1–2 giờ/seed, TOH/TIH lâu hơn vì lưới tới 1.200 bước. Tổng mỗi biến thể có thể mất gần một ngày; chạy các biến thể trên các máy khác nhau được.

## 5. Gửi lại

Cả thư mục `results/peae_V/` của mỗi biến thể (trừ file `.pt` nếu nặng):
- `results_peae_V.json`: hiệu năng sạch (Macro-F1, PR-AUC, ROC-AUC, recall, precision; từng seed và trung bình).
- `stage6/results_peae_V_seed*_mincost_*.json`: kết quả tấn công.
- Log màn hình của bước train (để xem epoch dừng sớm).

## 6. Số của PEAE gốc để so sánh

| | PEAE gốc |
|---|---|
| Macro-F1 sạch | 0,8358 ± 0,0060 |
| ROC-AUC sạch | 0,8898 ± 0,0019 |
| ADAPTIVE-STC-LV, ASR ở 30 / 120 / 600 / 1.200 giao dịch | 33,3% / 55,6% / 82,7% / 92,1% |
| TIH, ASR ở 1.200 giao dịch | 0% |
| TOH, ASR ở 1.200 giao dịch | 14,7% |

Kết quả cần rút ra: biến thể nào làm ASR của ADAPTIVE giảm mạnh mà không làm hiệu năng sạch giảm nhiều; `meanpool` có làm TIH lật được ví không.
