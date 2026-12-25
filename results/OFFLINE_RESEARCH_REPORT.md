# Báo cáo kết quả thực nghiệm offline trên PhysioMio (1000 Hz, 20–450 Hz + Notch 50 Hz)

## 1. Phân nhóm bệnh nhân & Lưu ý khoa học về điểm FMA

> **LƯU Ý BẮT BUỘC:** PhysioMio khong co tong diem FMA-UE (0-66). Cac chi so FMA trong bao cao nay la proxy tu 15 dong tac ban tay/co tay (diem 0-2 moi dong tac, toi da 30 diem) lay tu luot do tay liet dau tien.

| Nhóm đối tượng (proxy từ 15 động tác tay, tối đa 30 điểm) | Số BN | Trung vị FMA tay proxy (%) | Khoảng (%) | Tay lành ≥2 lượt (loại 1 lượt) | Tay liệt ≥2 lượt (loại 1 lượt) | Tay liệt ≥3 lượt (cho Cal-2) |
|---|---:|---:|---|---:|---:|---:|
| `FMA(MassExtension) = 1` (mở tay một phần) | 10 | 56.7% | 33.3–93.3% | 7 (loại 3) | 10 (loại 0) | 6 |
| `FMA tay proxy ∈ [30%, 80%]` (mức trung bình) | 21 | 50.0% | 30.0–76.7% | 18 (loại 3) | 21 (loại 0) | 16 |
| Toàn bộ 48 bệnh nhân | 48 | 75.0% | 0.0–100.0% | 43 (loại 5) | 46 (loại 2) | 37 |

## 2. Cấu hình kênh giải phẫu trên lưới 4×16 (đã lật gương theo cột 15 = xương trụ)

- `ch64`: Toàn bộ 64 kênh đơn cực (4×16) trừ trung bình chung (CAR).
- `ch16`: 16 kênh lưỡng cực dọc cẳng tay (`hàng 1 − hàng 3`, đủ 16 cột 1..16).
- `ch8`: 8 kênh lưỡng cực cách đều (`hàng 1 − hàng 3`, cột `1, 3, 5, 7, 9, 11, 13, 15`).
- `ch4`: 4 kênh lưỡng cực cặp gấp–duỗi (`hàng 1 − hàng 3`, cơ gấp FDS/FCR cột `2, 3` + cơ duỗi EDC cột `15, 16`).
- `ch2`: 2 kênh lưỡng cực tối thiểu (`hàng 1 − hàng 3`, cơ gấp cột `3` + cơ duỗi cột `15`).

## 3. Kết quả thí nghiệm giảm kênh (64 → 16 → 8 → 4 → 2) — Balanced Accuracy (%)

Giao thức cross-recording chặt (KHÔNG cắt trong cùng đoạn 4 s): Zero-shot LOSO và Cal-1 (`01.parquet`) đều chấm trên các lượt ghi độc lập `rec ≥ 2`; Cal-2 (`01–02.parquet`, chỉ có ở tay liệt có ≥ 3 lượt) chấm trên `rec ≥ 3`.

### 3.1. `FMA(MassExtension) = 1` (mở tay một phần)

| Tay | Kịch bản | n BN | 64 kênh | 16 kênh | 8 kênh | 4 kênh (2,3,15,16) | 2 kênh (3,15) |
|---|---|---:|---:|---:|---:|---:|---:|
| Tay lành | LOSO Zero-shot (eval rec≥2) | 7 | 79.9% (F1 77.0%) | 81.0% (F1 76.6%) | 85.5% (F1 82.4%) | 65.0% (F1 62.3%) | 69.6% (F1 66.7%) |
| Tay lành | LOSO + Cal-1 (01.pq → rec≥2) | 7 | 100.0% (F1 100.0%) | 95.4% (F1 94.7%) | 90.5% (F1 89.0%) | 91.9% (F1 90.2%) | 94.4% (F1 92.9%) |
| Tay liệt | LOSO Zero-shot (eval rec≥2) | 10 | 77.9% (F1 73.8%) | 84.3% (F1 81.5%) | 84.9% (F1 82.1%) | 83.5% (F1 81.3%) | 83.2% (F1 81.2%) |
| Tay liệt | LOSO + Cal-1 (01.pq → rec≥2) | 10 | 86.8% (F1 84.6%) | 83.9% (F1 81.9%) | 88.1% (F1 86.5%) | 78.8% (F1 77.8%) | 79.0% (F1 77.1%) |
| Tay liệt | LOSO Zero-shot (eval rec≥3) | 6 | 76.0% (F1 72.0%) | 74.9% (F1 71.1%) | 77.9% (F1 74.2%) | 73.7% (F1 70.3%) | 72.2% (F1 68.6%) |
| Tay liệt | LOSO + Cal-1 (01.pq → rec≥3) | 6 | 72.5% (F1 68.2%) | 67.4% (F1 63.6%) | 77.3% (F1 74.4%) | 63.7% (F1 62.3%) | 60.0% (F1 57.4%) |
| Tay liệt | LOSO + Cal-2 (01-02.pq → rec≥3) | 6 | 78.8% (F1 74.3%) | 74.9% (F1 73.9%) | 80.2% (F1 79.1%) | 63.4% (F1 60.0%) | 62.0% (F1 60.4%) |

### 3.2. `FMA tay proxy ∈ [30%, 80%]` (mức trung bình)

| Tay | Kịch bản | n BN | 64 kênh | 16 kênh | 8 kênh | 4 kênh (2,3,15,16) | 2 kênh (3,15) |
|---|---|---:|---:|---:|---:|---:|---:|
| Tay lành | LOSO Zero-shot (eval rec≥2) | 18 | 78.7% (F1 76.2%) | 81.3% (F1 78.5%) | 82.7% (F1 79.4%) | 74.4% (F1 71.2%) | 76.2% (F1 72.9%) |
| Tay lành | LOSO + Cal-1 (01.pq → rec≥2) | 18 | 99.2% (F1 99.2%) | 97.1% (F1 96.7%) | 94.5% (F1 93.8%) | 96.2% (F1 95.5%) | 95.5% (F1 94.7%) |
| Tay liệt | LOSO Zero-shot (eval rec≥2) | 21 | 76.1% (F1 72.0%) | 77.3% (F1 73.2%) | 77.8% (F1 73.8%) | 75.2% (F1 71.3%) | 75.4% (F1 71.7%) |
| Tay liệt | LOSO + Cal-1 (01.pq → rec≥2) | 21 | 80.2% (F1 76.7%) | 78.3% (F1 74.7%) | 78.7% (F1 75.5%) | 77.8% (F1 75.6%) | 80.7% (F1 77.8%) |
| Tay liệt | LOSO Zero-shot (eval rec≥3) | 16 | 74.0% (F1 69.3%) | 73.4% (F1 68.7%) | 74.0% (F1 69.1%) | 72.7% (F1 69.0%) | 73.1% (F1 69.7%) |
| Tay liệt | LOSO + Cal-1 (01.pq → rec≥3) | 16 | 71.0% (F1 66.0%) | 68.3% (F1 63.0%) | 70.1% (F1 65.6%) | 67.7% (F1 64.4%) | 73.9% (F1 70.2%) |
| Tay liệt | LOSO + Cal-2 (01-02.pq → rec≥3) | 16 | 78.7% (F1 73.7%) | 79.8% (F1 77.5%) | 80.9% (F1 78.1%) | 74.8% (F1 72.0%) | 76.5% (F1 74.2%) |

### 3.3. Toàn bộ 48 bệnh nhân

| Tay | Kịch bản | n BN | 64 kênh | 16 kênh | 8 kênh | 4 kênh (2,3,15,16) | 2 kênh (3,15) |
|---|---|---:|---:|---:|---:|---:|---:|
| Tay lành | LOSO Zero-shot (eval rec≥2) | 43 | 85.2% (F1 83.4%) | 85.1% (F1 83.1%) | 84.5% (F1 82.1%) | 78.4% (F1 75.5%) | 80.6% (F1 77.6%) |
| Tay lành | LOSO + Cal-1 (01.pq → rec≥2) | 43 | 99.6% (F1 99.6%) | 98.4% (F1 98.3%) | 97.6% (F1 97.3%) | 98.3% (F1 98.0%) | 96.5% (F1 95.9%) |
| Tay liệt | LOSO Zero-shot (eval rec≥2) | 46 | 78.0% (F1 74.4%) | 79.1% (F1 75.2%) | 79.6% (F1 75.7%) | 76.7% (F1 72.8%) | 76.2% (F1 72.6%) |
| Tay liệt | LOSO + Cal-1 (01.pq → rec≥2) | 46 | 82.2% (F1 78.6%) | 79.4% (F1 75.3%) | 81.6% (F1 78.4%) | 78.1% (F1 75.5%) | 80.0% (F1 77.1%) |
| Tay liệt | LOSO Zero-shot (eval rec≥3) | 37 | 80.1% (F1 76.9%) | 80.9% (F1 77.8%) | 80.8% (F1 77.4%) | 79.0% (F1 75.9%) | 78.3% (F1 75.4%) |
| Tay liệt | LOSO + Cal-1 (01.pq → rec≥3) | 37 | 74.4% (F1 69.1%) | 72.4% (F1 67.0%) | 76.9% (F1 73.0%) | 70.3% (F1 66.7%) | 74.3% (F1 71.3%) |
| Tay liệt | LOSO + Cal-2 (01-02.pq → rec≥3) | 37 | 80.0% (F1 75.7%) | 79.5% (F1 76.0%) | 81.9% (F1 79.0%) | 77.6% (F1 74.7%) | 77.5% (F1 75.0%) |

### 3.4. Hiệu chuẩn ngắn có giúp không? (tay liệt, LDA, so cặp trên cùng lượt test)

Số dương là tốt hơn zero-shot. p chưa hiệu chỉnh cho so sánh nhiều lần, nên p < 0.05 ở một ô riêng lẻ chưa phải bằng chứng.

| Nhóm | Kênh | Kịch bản | n BN | Δ Bal Acc (điểm) | Số BN kém đi | Wilcoxon p |
|---|---|---|---:|---:|---:|---:|
| `fma_ext_1` | `ch64` | `cal1_eval_rec2plus` | 10 | +8.9 | 2 | 0.0488 |
| `fma_ext_1` | `ch64` | `cal1_eval_rec3plus` | 6 | -3.4 | 4 | 0.562 |
| `fma_ext_1` | `ch64` | `cal2_eval_rec3plus` | 6 | +2.8 | 3 | 1 |
| `fma_ext_1` | `ch16` | `cal1_eval_rec2plus` | 10 | -0.3 | 2 | 0.812 |
| `fma_ext_1` | `ch16` | `cal1_eval_rec3plus` | 6 | -7.4 | 4 | 0.219 |
| `fma_ext_1` | `ch16` | `cal2_eval_rec3plus` | 6 | +0.0 | 2 | 1 |
| `fma_ext_1` | `ch8` | `cal1_eval_rec2plus` | 10 | +3.2 | 2 | 0.375 |
| `fma_ext_1` | `ch8` | `cal1_eval_rec3plus` | 6 | -0.6 | 2 | 1 |
| `fma_ext_1` | `ch8` | `cal2_eval_rec3plus` | 6 | +2.3 | 1 | 0.438 |
| `fma_ext_1` | `ch4` | `cal1_eval_rec2plus` | 10 | -4.8 | 3 | 0.945 |
| `fma_ext_1` | `ch4` | `cal1_eval_rec3plus` | 6 | -9.9 | 3 | 0.438 |
| `fma_ext_1` | `ch4` | `cal2_eval_rec3plus` | 6 | -10.3 | 4 | 0.125 |
| `fma_ext_1` | `ch2` | `cal1_eval_rec2plus` | 10 | -4.2 | 3 | 1 |
| `fma_ext_1` | `ch2` | `cal1_eval_rec3plus` | 6 | -12.2 | 3 | 0.625 |
| `fma_ext_1` | `ch2` | `cal2_eval_rec3plus` | 6 | -10.2 | 3 | 0.312 |
| `fma_hand_30_80` | `ch64` | `cal1_eval_rec2plus` | 21 | +4.1 | 9 | 0.355 |
| `fma_hand_30_80` | `ch64` | `cal1_eval_rec3plus` | 16 | -3.0 | 11 | 0.252 |
| `fma_hand_30_80` | `ch64` | `cal2_eval_rec3plus` | 16 | +4.8 | 7 | 0.562 |
| `fma_hand_30_80` | `ch16` | `cal1_eval_rec2plus` | 21 | +1.1 | 9 | 0.948 |
| `fma_hand_30_80` | `ch16` | `cal1_eval_rec3plus` | 16 | -5.1 | 11 | 0.231 |
| `fma_hand_30_80` | `ch16` | `cal2_eval_rec3plus` | 16 | +6.4 | 5 | 0.156 |
| `fma_hand_30_80` | `ch8` | `cal1_eval_rec2plus` | 21 | +0.9 | 9 | 0.983 |
| `fma_hand_30_80` | `ch8` | `cal1_eval_rec3plus` | 16 | -3.8 | 10 | 0.298 |
| `fma_hand_30_80` | `ch8` | `cal2_eval_rec3plus` | 16 | +7.0 | 2 | 0.0268 |
| `fma_hand_30_80` | `ch4` | `cal1_eval_rec2plus` | 21 | +2.7 | 7 | 0.469 |
| `fma_hand_30_80` | `ch4` | `cal1_eval_rec3plus` | 16 | -5.1 | 8 | 0.532 |
| `fma_hand_30_80` | `ch4` | `cal2_eval_rec3plus` | 16 | +2.0 | 5 | 0.307 |
| `fma_hand_30_80` | `ch2` | `cal1_eval_rec2plus` | 21 | +5.3 | 5 | 0.0731 |
| `fma_hand_30_80` | `ch2` | `cal1_eval_rec3plus` | 16 | +0.8 | 6 | 0.532 |
| `fma_hand_30_80` | `ch2` | `cal2_eval_rec3plus` | 16 | +3.4 | 6 | 0.394 |
| `all_48` | `ch64` | `cal1_eval_rec2plus` | 46 | +4.2 | 19 | 0.261 |
| `all_48` | `ch64` | `cal1_eval_rec3plus` | 37 | -5.7 | 22 | 0.0896 |
| `all_48` | `ch64` | `cal2_eval_rec3plus` | 37 | -0.1 | 18 | 0.763 |
| `all_48` | `ch16` | `cal1_eval_rec2plus` | 46 | +0.2 | 21 | 0.684 |
| `all_48` | `ch16` | `cal1_eval_rec3plus` | 37 | -8.5 | 25 | 0.0206 |
| `all_48` | `ch16` | `cal2_eval_rec3plus` | 37 | -1.4 | 16 | 0.791 |
| `all_48` | `ch8` | `cal1_eval_rec2plus` | 46 | +2.0 | 19 | 0.831 |
| `all_48` | `ch8` | `cal1_eval_rec3plus` | 37 | -3.9 | 20 | 0.158 |
| `all_48` | `ch8` | `cal2_eval_rec3plus` | 37 | +1.1 | 12 | 0.53 |
| `all_48` | `ch4` | `cal1_eval_rec2plus` | 46 | +1.4 | 17 | 0.381 |
| `all_48` | `ch4` | `cal1_eval_rec3plus` | 37 | -8.7 | 20 | 0.0812 |
| `all_48` | `ch4` | `cal2_eval_rec3plus` | 37 | -1.4 | 17 | 0.759 |
| `all_48` | `ch2` | `cal1_eval_rec2plus` | 46 | +3.8 | 12 | 0.021 |
| `all_48` | `ch2` | `cal1_eval_rec3plus` | 37 | -3.9 | 15 | 0.928 |
| `all_48` | `ch2` | `cal2_eval_rec3plus` | 37 | -0.7 | 13 | 0.534 |

## 4. Chỉ số đồng co cơ gấp–duỗi (Co-activation Index — CI)

| Nhóm FMA tay proxy | Cặp kênh | n cặp | CI_FW khi Mở (Lành) | CI_FW khi Mở (Liệt) | Δ (Liệt − Lành) | Wilcoxon p | Tỷ lệ gấp cản duỗi (Lành → Liệt) |
|---|---|---:|---:|---:|---:|---:|---|
| `FMA(MassExtension) = 1` (mở tay một phần) | `4ch_cols_2_3_vs_15_16` | 10 | 0.650 ± 0.258 | 0.642 ± 0.230 | -0.007 | 0.4316 | 0.366 → 0.357 (p=0.5566) |
| `FMA(MassExtension) = 1` (mở tay một phần) | `2ch_col_3_vs_15` | 10 | 0.581 ± 0.310 | 0.601 ± 0.244 | +0.019 | 0.9219 | 0.373 → 0.361 (p=1) |
| `FMA tay proxy ∈ [30%, 80%]` (mức trung bình) | `4ch_cols_2_3_vs_15_16` | 21 | 0.667 ± 0.230 | 0.631 ± 0.187 | -0.037 | 0.5168 | 0.384 → 0.383 (p=0.3926) |
| `FMA tay proxy ∈ [30%, 80%]` (mức trung bình) | `2ch_col_3_vs_15` | 21 | 0.633 ± 0.269 | 0.594 ± 0.204 | -0.039 | 0.4524 | 0.414 → 0.371 (p=0.4524) |
| Toàn bộ 48 bệnh nhân | `4ch_cols_2_3_vs_15_16` | 48 | 0.597 ± 0.227 | 0.590 ± 0.191 | -0.006 | 0.6219 | 0.374 → 0.368 (p=0.703) |
| Toàn bộ 48 bệnh nhân | `2ch_col_3_vs_15` | 48 | 0.584 ± 0.263 | 0.582 ± 0.207 | -0.002 | 0.9878 | 0.377 → 0.361 (p=0.7335) |

CI tính từ hai vị trí này chưa phân biệt được tay liệt với tay lành, nên không được dùng làm chỉ số co cứng; trong firmware nó chỉ dùng để giảm bớt lực hỗ trợ.

## 5. So sánh mô hình nhẹ: ML cổ điển (5 đặc trưng TD) vs. 1D-CNN lượng tử hóa int8 (TFLite Micro)

> **Ghi chú giao thức & độ trễ:** ML cổ điển đánh giá bằng LOSO (47 BN huấn luyện); 1D-CNN đánh giá bằng 5-fold Stratified Subject-Grouped CV (0 trùng lặp bệnh nhân giữa train/test). Độ trễ suy luận ESP32-S3 là **ước tính phân tích** từ số phép toán (MACs/nút cây), chưa đo trên mạch thật.
>
> **`Firmware`** = mô hình quần thể + chuẩn hóa bằng lượt hiệu chuẩn của bệnh nhân. Đây là cấu hình găng thật chạy (với LDA). `Cal-1` còn trộn thêm mô hình riêng của bệnh nhân, firmware chưa có phần này.

| Nhóm | Kênh | Kịch bản | Mô hình | Bal Acc (%) | Macro F1 (%) | Ext Recall (%) | Kích thước (KB) | MACs/Ops | Độ trễ ESP32-S3 ước tính (ms) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `fma_ext_1` | `ch4` | Firmware | `LDA` | 85.0% [76.8; 92.1] | 83.6% | 76.9% | 0.402 | 60 | 0.034 |
| `fma_ext_1` | `ch4` | Firmware | `LinearSVM` | 84.2% [73.7; 93.4] | 82.8% | 78.9% | 0.402 | 60 | 0.034 |
| `fma_ext_1` | `ch4` | Firmware | `RBF_SVM` | 82.9% [75.4; 90.5] | 80.6% | 78.1% | 271.39 | 129,396 | 9.182 |
| `fma_ext_1` | `ch4` | Firmware | `RF` | 80.9% [71.5; 89.6] | 78.9% | 78.9% | 479.76 | 500 | 0.105 |
| `fma_ext_1` | `ch4` | Cal-1 | `LDA` | 78.8% [59.7; 92.4] | 77.8% | 73.8% | 0.402 | 60 | 0.034 |
| `fma_ext_1` | `ch4` | Cal-1 | `LinearSVM` | 88.2% [78.2; 96.0] | 86.8% | 76.5% | 0.402 | 60 | 0.034 |
| `fma_ext_1` | `ch4` | Cal-1 | `RBF_SVM` | 86.7% [77.7; 94.3] | 84.9% | 80.2% | 271.39 | 129,396 | 9.182 |
| `fma_ext_1` | `ch4` | Cal-1 | `RF` | 83.8% [74.2; 91.7] | 81.3% | 83.0% | 479.76 | 500 | 0.105 |
| `fma_ext_1` | `ch2` | Firmware | `LDA` | 81.5% [70.3; 91.2] | 79.8% | 66.8% | 0.207 | 30 | 0.032 |
| `fma_ext_1` | `ch2` | Firmware | `LinearSVM` | 81.3% [70.6; 90.7] | 79.4% | 70.8% | 0.207 | 30 | 0.032 |
| `fma_ext_1` | `ch2` | Firmware | `RBF_SVM` | 80.9% [69.6; 90.7] | 79.4% | 68.9% | 173.67 | 77,763 | 6.325 |
| `fma_ext_1` | `ch2` | Firmware | `RF` | 80.9% [70.2; 90.2] | 79.7% | 70.5% | 541.67 | 500 | 0.105 |
| `fma_ext_1` | `ch2` | Cal-1 | `LDA` | 79.0% [63.4; 92.3] | 77.1% | 77.1% | 0.207 | 30 | 0.032 |
| `fma_ext_1` | `ch2` | Cal-1 | `LinearSVM` | 82.0% [70.4; 92.5] | 80.0% | 68.8% | 0.207 | 30 | 0.032 |
| `fma_ext_1` | `ch2` | Cal-1 | `RBF_SVM` | 83.0% [73.5; 91.8] | 81.3% | 71.0% | 173.67 | 77,763 | 6.325 |
| `fma_ext_1` | `ch2` | Cal-1 | `RF` | 84.0% [75.2; 91.8] | 82.2% | 75.6% | 541.67 | 500 | 0.105 |
| `fma_hand_30_80` | `ch4` | Firmware | `LDA` | 78.9% [72.3; 85.1] | 76.1% | 66.0% | 0.402 | 60 | 0.034 |
| `fma_hand_30_80` | `ch4` | Firmware | `LinearSVM` | 80.3% [73.4; 86.8] | 78.4% | 70.7% | 0.402 | 60 | 0.034 |
| `fma_hand_30_80` | `ch4` | Firmware | `RBF_SVM` | 75.6% [68.0; 82.3] | 72.8% | 71.6% | 271.39 | 129,396 | 9.182 |
| `fma_hand_30_80` | `ch4` | Firmware | `RF` | 76.1% [69.5; 82.3] | 73.3% | 71.8% | 479.76 | 500 | 0.105 |
| `fma_hand_30_80` | `ch4` | Cal-1 | `LDA` | 77.8% [67.3; 86.8] | 75.6% | 71.1% | 0.402 | 60 | 0.034 |
| `fma_hand_30_80` | `ch4` | Cal-1 | `LinearSVM` | 83.8% [76.9; 90.1] | 81.6% | 74.3% | 0.402 | 60 | 0.034 |
| `fma_hand_30_80` | `ch4` | Cal-1 | `RBF_SVM` | 81.5% [74.5; 87.8] | 78.6% | 76.1% | 271.39 | 129,396 | 9.182 |
| `fma_hand_30_80` | `ch4` | Cal-1 | `RF` | 82.3% [74.9; 88.5] | 79.4% | 79.4% | 479.76 | 500 | 0.105 |
| `fma_hand_30_80` | `ch2` | Firmware | `LDA` | 77.7% [70.5; 84.4] | 75.0% | 61.8% | 0.207 | 30 | 0.032 |
| `fma_hand_30_80` | `ch2` | Firmware | `LinearSVM` | 79.2% [72.1; 85.7] | 77.1% | 67.5% | 0.207 | 30 | 0.032 |
| `fma_hand_30_80` | `ch2` | Firmware | `RBF_SVM` | 75.3% [67.6; 82.7] | 73.1% | 67.5% | 173.67 | 77,763 | 6.325 |
| `fma_hand_30_80` | `ch2` | Firmware | `RF` | 76.1% [69.2; 82.8] | 73.7% | 65.5% | 541.67 | 500 | 0.105 |
| `fma_hand_30_80` | `ch2` | Cal-1 | `LDA` | 80.7% [72.3; 88.0] | 77.8% | 78.0% | 0.207 | 30 | 0.032 |
| `fma_hand_30_80` | `ch2` | Cal-1 | `LinearSVM` | 82.0% [74.7; 88.8] | 79.3% | 72.4% | 0.207 | 30 | 0.032 |
| `fma_hand_30_80` | `ch2` | Cal-1 | `RBF_SVM` | 80.2% [71.1; 87.6] | 78.1% | 73.2% | 173.67 | 77,763 | 6.325 |
| `fma_hand_30_80` | `ch2` | Cal-1 | `RF` | 82.3% [74.9; 88.7] | 79.9% | 77.0% | 541.67 | 500 | 0.105 |
| `all_48` | `ch4` | Firmware | `LDA` | 79.9% [75.3; 84.2] | 77.2% | 68.9% | 0.402 | 60 | 0.034 |
| `all_48` | `ch4` | Firmware | `LinearSVM` | 80.1% [75.8; 84.5] | 77.7% | 72.8% | 0.402 | 60 | 0.034 |
| `all_48` | `ch4` | Firmware | `RBF_SVM` | 77.2% [72.2; 82.0] | 74.5% | 72.5% | 271.39 | 129,396 | 9.182 |
| `all_48` | `ch4` | Firmware | `RF` | 78.9% [74.5; 83.3] | 76.5% | 74.1% | 479.76 | 500 | 0.105 |
| `all_48` | `ch4` | Cal-1 | `LDA` | 78.1% [71.7; 84.2] | 75.5% | 72.3% | 0.402 | 60 | 0.034 |
| `all_48` | `ch4` | Cal-1 | `LinearSVM` | 84.2% [80.2; 88.2] | 81.7% | 76.5% | 0.402 | 60 | 0.034 |
| `all_48` | `ch4` | Cal-1 | `RBF_SVM` | 81.8% [77.1; 86.1] | 78.9% | 79.2% | 271.39 | 129,396 | 9.182 |
| `all_48` | `ch4` | Cal-1 | `RF` | 82.7% [78.0; 87.2] | 80.4% | 79.2% | 479.76 | 500 | 0.105 |
| `all_48` | `ch2` | Firmware | `LDA` | 77.9% [73.0; 82.7] | 75.1% | 64.0% | 0.207 | 30 | 0.032 |
| `all_48` | `ch2` | Firmware | `LinearSVM` | 78.2% [73.5; 82.8] | 75.6% | 68.8% | 0.207 | 30 | 0.032 |
| `all_48` | `ch2` | Firmware | `RBF_SVM` | 75.3% [70.2; 80.2] | 72.6% | 67.4% | 173.67 | 77,763 | 6.325 |
| `all_48` | `ch2` | Firmware | `RF` | 76.9% [72.2; 81.7] | 74.6% | 65.8% | 541.67 | 500 | 0.105 |
| `all_48` | `ch2` | Cal-1 | `LDA` | 80.0% [74.8; 85.2] | 77.1% | 73.8% | 0.207 | 30 | 0.032 |
| `all_48` | `ch2` | Cal-1 | `LinearSVM` | 80.8% [76.3; 85.3] | 78.3% | 70.6% | 0.207 | 30 | 0.032 |
| `all_48` | `ch2` | Cal-1 | `RBF_SVM` | 79.5% [74.1; 84.5] | 77.0% | 74.8% | 173.67 | 77,763 | 6.325 |
| `all_48` | `ch2` | Cal-1 | `RF` | 80.0% [74.6; 85.1] | 77.8% | 73.0% | 541.67 | 500 | 0.105 |
| `fma_ext_1` | `ch4` | Cal-1 | `TinyCNN_fp32` | 77.9% [65.2; 89.9] | 74.5% | 80.6% | 6.39 | 58,332 | 4.39 |
| `fma_ext_1` | `ch4` | Cal-1 | `TinyCNN_int8_TFLM` | 77.9% [65.2; 89.8] | 74.4% | 80.5% | 12.8 | 58,332 | 1.27 |
| `fma_ext_1` | `ch2` | Cal-1 | `TinyCNN_fp32` | 77.1% [65.3; 87.3] | 72.8% | 79.2% | 5.54 | 36,732 | 2.95 |
| `fma_ext_1` | `ch2` | Cal-1 | `TinyCNN_int8_TFLM` | 77.1% [65.3; 87.3] | 72.7% | 78.9% | 12.59 | 36,732 | 0.91 |
| `fma_hand_30_80` | `ch4` | Cal-1 | `TinyCNN_fp32` | 76.3% [67.8; 84.2] | 72.5% | 76.7% | 6.39 | 58,332 | 4.39 |
| `fma_hand_30_80` | `ch4` | Cal-1 | `TinyCNN_int8_TFLM` | 76.3% [67.8; 84.3] | 72.5% | 76.6% | 12.8 | 58,332 | 1.27 |
| `fma_hand_30_80` | `ch2` | Cal-1 | `TinyCNN_fp32` | 75.4% [68.3; 82.8] | 71.5% | 77.4% | 5.54 | 36,732 | 2.95 |
| `fma_hand_30_80` | `ch2` | Cal-1 | `TinyCNN_int8_TFLM` | 75.6% [68.5; 82.9] | 71.7% | 77.1% | 12.59 | 36,732 | 0.91 |
| `all_48` | `ch4` | Cal-1 | `TinyCNN_fp32` | 78.3% [73.0; 83.3] | 74.5% | 78.5% | 6.39 | 58,332 | 4.39 |
| `all_48` | `ch4` | Cal-1 | `TinyCNN_int8_TFLM` | 78.3% [73.0; 83.3] | 74.4% | 78.4% | 12.8 | 58,332 | 1.27 |
| `all_48` | `ch2` | Cal-1 | `TinyCNN_fp32` | 76.3% [71.6; 80.9] | 72.0% | 75.4% | 5.54 | 36,732 | 2.95 |
| `all_48` | `ch2` | Cal-1 | `TinyCNN_int8_TFLM` | 76.3% [71.5; 80.8] | 72.0% | 75.0% | 12.59 | 36,732 | 0.91 |

### Chi tiết đóng gói TFLite Micro int8 (1D-CNN)

- **ch4**: `results/tiny_emg_1dcnn_ch4_int8.tflite` — kích thước thật **12.8 KB** (13104 bytes, đạt mục tiêu < 50 KB), 1635 tham số, 58,332 MACs, Tensor Arena ước tính ~11.1 KB, độ trễ suy luận ước tính trên ESP32-S3: 1.27–4.39 ms.
- **ch2**: `results/tiny_emg_1dcnn_ch2_int8.tflite` — kích thước thật **12.59 KB** (12888 bytes, đạt mục tiêu < 50 KB), 1419 tham số, 36,732 MACs, Tensor Arena ước tính ~10.7 KB, độ trễ suy luận ước tính trên ESP32-S3: 0.91–2.95 ms.

## 6. Giới hạn bắt buộc phải nêu khi trích dẫn các số trên

- **Một lần thử mỗi động tác:** mỗi lượt ghi chỉ có một đoạn giữ khoảng 4 giây cho mỗi lớp. Các cửa sổ 200 ms trong đoạn chồng lấn 75%, nên cỡ mẫu thật là số bệnh nhân, không phải số cửa sổ.
- **Thứ tự cố định:** cả 329 lượt ghi có cùng thứ tự động tác (Nghỉ đứng đầu, Nắm thứ 2, Mở thứ 12). Không tách được ý định khỏi thời điểm đo, ví dụ mỏi cơ hay điện cực trôi. Khi tự thu dữ liệu phải xáo thứ tự.
- **Cùng ngày đo:** lượt 1 và lượt 2 cùng ngày ở 43/43 tay lành và 38/46 tay liệt. Vì vậy kết quả hiệu chuẩn của tay lành chưa đo ảnh hưởng của việc đeo lại điện cực sang ngày khác. Với tay liệt, phần lớn các lượt chấm là khác ngày; so sánh cùng ngày và khác ngày có trong `results/report_numbers.txt`.
- **Không có lúc chuyển động tác:** dữ liệu chỉ có đoạn giữ ổn định. Khi dùng thật độ chính xác có thể thấp hơn.
- **Chọn cột kênh trên toàn bộ 48 bệnh nhân:** vị trí ch4 và ch2 lấy từ bản đồ biên độ gồm cả người test, nên hai cấu hình này lạc quan nhẹ.
- **Phần cứng khác:** PhysioMio dùng điện cực và bộ khuếch đại khác SEN0240. Chưa có số nào ở đây đo trên găng thật.

## 7. Nguồn dữ liệu

Ilg J., Oldemeier A.C.R., Fieweger M., Deuschel L., Rieckmann P., Young P., Krause S., Lueth T.C. *PhysioMio: bilateral and longitudinal HD-sEMG dataset of 16 hand gestures from 48 stroke patients.* Scientific Data 13 (2026). https://www.nature.com/articles/s41597-026-06557-0

Dữ liệu dùng theo PhysioMio Data Use Agreement: nghiên cứu phải có chấp thuận của hội đồng đạo đức, không phân phối lại dữ liệu, trích dẫn nguồn, và xóa bản sao khi kết thúc đề tài.
