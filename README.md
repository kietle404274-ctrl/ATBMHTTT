# Phát hiện bất thường trên HAI ICS Dataset (DT049)

Đồ án môn học **An toàn Bảo mật Mạng và Hệ thống Thông tin** — Khoa Công nghệ Thông tin, Trường Đại học Tài nguyên và Môi trường TP.HCM.

- **Sinh viên thực hiện:** Lê Vũ Kiệt (`1150080100` — `11_ĐH_CNPM2`)
- **Giảng viên hướng dẫn:** ThS. Phạm Trọng Huynh
- **Bài báo nền tảng:** K. Kuchar & R. Fujdiak (2025), *"Analyzing anomalies in industrial networks: A data-driven approach to enhance security in manufacturing processes"*, *Computers & Security*, 153, 104395.

---

## 1. Tổng quan đề tài

Đề tài tái lập mô hình mạng nơ-ron sâu tuần tự (`Sequential DNN`) của Kuchar và Fujdiak trên bộ dữ liệu hệ thống điều khiển công nghiệp **HAI 21.03**, phân tích sáu hạn chế kỹ thuật cốt lõi và đề xuất kiến trúc lai hai nhánh không nút thắt cổ chai **`BiMamba-iTransKAN`** kết hợp:

- **Nhánh A (Thời gian):** `Stabilized RevIN` → `Bi-Mamba` (Selective SSM tuyến tính $O(L)$) → `Fourier-KAN` → `RevIN Denormalize`.
- **Nhánh B (Liên cảm biến):** Đảo chiều token cảm biến → 2 tầng `Self-Masked iTransformer` (tích hợp `Fourier-KAN FFN` và mặt nạ đường chéo ở tầng 2) → `Fourier-KAN`.
- **Hợp nhất & Hậu xử lý:** `Gated Fusion` → chấm điểm cục bộ `Studentized Top-K` (làm mượt nhân quả 16 giây) → ngưỡng cực trị động `EVT/POT` kèm trễ `Hysteresis` và duy trì 10 giây, đồng thời xuất **Top-3 cảm biến nguyên nhân gốc (XAI)**.

---

## 2. Kết quả thực nghiệm chính (10 seed trên HAI 21.03)

| Mô hình | ROC-AUC | PR-AUC | R-AUC-ROC | VUS-ROC | VUS-PR | Event F1 | TaF1 | Phát hiện (/50) | FPR/h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Paper DNN (C&S 2025) | 0.9036 | 0.5062 | 0.9073 | 0.8844 | 0.5182 | 0.6620 | 0.5823 | 42.1 | 0.38 |
| Anomaly Transformer (ICLR 2022) | 0.9222 | 0.5819 | 0.9756 | 0.9701 | 0.6250 | 0.6712 | 0.6272 | 39.2 | 0.28 |
| TranAD (VLDB 2022) | 0.9261 | 0.5877 | 0.9775 | 0.9711 | 0.6291 | 0.6604 | 0.6223 | 39.8 | 0.32 |
| TimesNet (ICLR 2023) | 0.9222 | 0.5861 | 0.9765 | 0.9705 | 0.6285 | 0.6656 | 0.6199 | 40.9 | 0.33 |
| PatchTST (ICLR 2023) | 0.8588 | 0.3547 | 0.9277 | 0.9163 | 0.3847 | 0.5785 | 0.4534 | 30.9 | 0.28 |
| **BiMamba-iTransKAN (Đề xuất)** | **0.9338** | **0.6292** | **0.9754** | **0.9692** | **0.6706** | **0.7628** | **0.6458** | **42.5** | **0.19** |

- **Kiểm định thống kê 10 seed (`Event F1`):** vượt trội có ý nghĩa thống kê trước toàn bộ 5 mô hình đối chứng (`p < 0.0001` theo Paired t-test, `p = 0.00195` theo Wilcoxon).
- **Khả năng giải thích (XAI Top-3):** định vị đúng phân hệ nguồn gốc tấn công đạt **98.0% (49/50 cuộc tấn công)**.
- **Độ ổn định đa tập (`HAI 21.03`, `HAI 20.07`, `PSM`):** dẫn đầu trung bình `Mean ROC-AUC = 0.8290` trên cả 3 bộ dữ liệu.

---

## 3. Cấu trúc thư mục dự án

```text
.
├── configs/                    # Cấu hình thực nghiệm (config.yaml, config.json)
├── diagrams/                   # Sơ đồ kiến trúc, Ablation và Pipeline 6 bước (Draw.io)
│   └── Kien_Truc_DT049_Cuoi_Ky.drawio
├── docs/                       # Ghi chú phân tích bài báo gốc
├── notebooks/                  # Notebook tổng hợp thực nghiệm & trực quan hóa kết quả
│   ├── dt049_final_report.ipynb
│   └── hai_dnn_reproduction.ipynb
├── outputs/
│   ├── figures/                # Toàn bộ biểu đồ thực nghiệm chèn trong báo cáo
│   ├── literature_stats.json   # Dữ liệu khảo sát công bố OpenAlex (2018-2025)
│   ├── ablation_loco_10seeds_*.csv/.json
│   ├── benchmark_sota_10seeds_*.csv/.json
│   └── cross_dataset_*.csv/.json
├── src/                        # Mã nguồn lõi
│   ├── dataset.py              # Bộ nạp dữ liệu chống rò rỉ (HAI 21.03, HAI 20.07, PSM)
│   ├── models.py               # Mô hình Sequential DNN bài báo gốc
│   ├── sota_models.py          # Kiến trúc BiMamba-iTransKAN (có cờ Ablation LOCO)
│   ├── sota_benchmarks.py      # Các mô hình đối chứng (Anomaly Transformer, TranAD, TimesNet, PatchTST)
│   ├── scoring.py              # Studentized Top-K, EVT/POT, Hysteresis & XAI Top-3
│   ├── metrics.py              # R-AUC, VUS, Event F1, TaF1, Paired t-test & Wilcoxon
│   └── protocol.py             # Giao thức huấn luyện và đánh giá thống nhất
├── tests/                      # Bộ kiểm thử đơn vị (37 unit tests)
├── run_10seed_full_study.py    # Script chạy toàn bộ thực nghiệm 10 seed (Ablation + SOTA)
├── run_cross_dataset_eval.py   # Script đánh giá đa tập (HAI 21.03, HAI 20.07, PSM)
├── build_notebook.py           # Script sinh và đồng bộ notebook báo cáo
└── requirements.txt            # Danh sách thư viện Python
```

---

## 4. Hướng dẫn cài đặt và chạy chương trình

### Yêu cầu môi trường
- Python 3.11+ (chạy được hoàn toàn trên CPU).

### Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Chạy bộ kiểm thử đơn vị (37 tests)
```bash
python -m pytest tests/ -v
```

### Dữ liệu thực nghiệm
Đặt các bộ dữ liệu gốc (không kèm trong repo do giới hạn dung lượng) tại thư mục dữ liệu và trỏ đường dẫn qua biến môi trường `DT049_DATA` hoặc file `configs/config.yaml`:
- **HAI 21.03 & HAI 20.07:** [icsdataset/hai](https://github.com/icsdataset/hai)
- **PSM (eBay):** [eBay/RANSynCoders](https://github.com/eBay/RANSynCoders)

### Chạy lại thực nghiệm
```bash
# Chạy toàn bộ 10-seed LOCO Ablation Study + 10-seed SOTA Benchmark trên HAI 21.03
python run_10seed_full_study.py

# Chạy kiểm chứng đa tập (HAI 21.03, HAI 20.07, PSM)
python run_cross_dataset_eval.py
```

### Xem báo cáo trực quan
Mở notebook [notebooks/dt049_final_report.ipynb](notebooks/dt049_final_report.ipynb) để xem đầy đủ bảng số liệu, kiểm định thống kê và toàn bộ biểu đồ thực nghiệm.
