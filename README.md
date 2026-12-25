# Găng Tay Phục Hồi Cảm Giác – Vận Động Chi Phí Thấp (Đề tài NCKH)

Dự án phần mềm, pipeline nghiên cứu offline trên PhysioMio, khung firmware ESP32-S3 (Bounded Shared Control) và bộ công cụ Python chẩn đoán cho bản mẫu găng tay phục hồi cảm giác–vận động (bản R&D đợt 1: 5–8 triệu VNĐ, không tự layout PCB AFE; tối ưu giá sau khi có kết quả thử nghiệm).

> **LƯU Ý PHẠM VI KHOA HỌC:**
> - Toàn bộ dữ liệu PhysioMio đọc chế độ *read-only* từ `../physiomio/data` (đổi trong `configs/default.yaml`).
> - **PhysioMio Data Use Agreement:** nghiên cứu phải được hội đồng đạo đức chấp thuận, không phân phối lại dữ liệu, không tái định danh, phải trích dẫn, và xóa bản sao khi kết thúc đề tài. `results/cache/` chứa tín hiệu của bệnh nhân nên **không được đưa lên GitHub hay gửi cho người khác** (đã có trong `.gitignore`).
> - PhysioMio **không có tổng điểm FMA-UE (0–66)**; mọi phân nhóm FMA trong dự án này được gắn nhãn minh bạch là **proxy từ 15 động tác bàn tay/cổ tay (0–2 điểm/động tác, tối đa 30 điểm)** lấy ở lượt đo tay liệt đầu tiên.
> - Mọi hạng mục yêu cầu phần cứng thật, đo FFT/độ trễ thực tế, thử nghiệm người khỏe mạnh và pilot bệnh viện (IRB) được tách riêng tại [protocols/hardware_clinical_todo.md](protocols/hardware_clinical_todo.md) — tuyệt đối không suy diễn số liệu offline thành kết quả phần cứng hay lâm sàng.

---

## Cấu trúc dự án

```text
rehab_glove_nckh/
├── Pipeline_Chi_Tiet_Du_An_Gang_Tay.docx  # Báo cáo pipeline (Mục 6: lọc dữ liệu, phương pháp, đầu ra)
├── configs/default.yaml              # Cấu hình fs=1000 Hz, lọc 20-450 Hz + notch 50 Hz, mapping kênh gấp/duỗi
├── research/                         # [Phần 1 & 2] Pipeline nghiên cứu offline trên PhysioMio
│   ├── cohort.py                     # Phân nhóm FMA tay proxy (FMA_ext=1, FMA_tay [30%,80%], toàn bộ 48 BN)
│   ├── preprocess.py                 # Đọc parquet, lật gương tay phải, 2048→1000 Hz, 20-450 Hz + notch 50 Hz, 200ms/50ms
│   ├── features.py                   # 5 đặc trưng TD (MAV, RMS, WL, ZC, SSC) + Co-activation Index (CI)
│   ├── channel_ablation.py           # Giảm kênh 64 → 16 → 8 → 4 → 2 (cross-recording LOSO zero-shot vs Cal-1 vs Cal-2)
│   ├── models_ml.py                  # So sánh LDA / LinearSVM / RBF_SVM / RF + xuất lda_weights_2ch.h và lda_weights_4ch.h
│   ├── models_cnn_tflite.py          # TinyEMG-1DCNN -> int8 TFLite Micro (< 50 KB) + C byte array
│   ├── firmware_sim.py               # Mô phỏng chuỗi quyết định của firmware: độ trễ thuật toán, tỷ lệ hỗ trợ nhầm lúc nghỉ
│   ├── report_numbers.py             # Bảng nhầm lẫn, chênh lệch theo cặp, mô phỏng tay lành -> results/report_numbers.txt
│   └── run_all_experiments.py        # Chạy trọn bộ pipeline và xuất bảng/biểu đồ/báo cáo vào results/
├── firmware/                         # [Phần 3] Khung firmware ESP32-S3 (PlatformIO) + lõi C++ kiểm thử được trên PC
│   ├── platformio.ini
│   ├── include/                      # config.h (chân, giới hạn an toàn, hệ số hiệu chuẩn cảm biến), calibration.h, command.h, ...
│   ├── src/                          # main.cpp: EMG 1000 Hz, quyết định ý định 20 Hz, điều khiển + E-STOP 100 Hz
│   └── sim_host/                     # test_firmware_core.cpp (an toàn), parity.cpp (so với code Python)
├── tools/                            # [Phần 4] Công cụ chẩn đoán tín hiệu & đối chiếu điện cực
│   ├── mock_glove_stream.py          # Giả lập luồng UDP JSON (1000 Hz) + sinh dữ liệu kiểm thử
│   ├── live_diagnostics.py           # Ghi UDP (EMG thô + telemetry) hoặc đọc CSV -> dạng sóng + phổ FFT 50 Hz + % mẫu bị mất
│   └── compare_electrodes_snr.py     # Đối chiếu SNR, nhiễu 50 Hz, mức nền Ag/AgCl vs điện cực khô
├── protocols/
│   ├── healthy_trial_checklist.md    # Checklist an toàn & mẫu biểu trống cho 3 bài test người khỏe mạnh
│   └── hardware_clinical_todo.md     # Danh mục TODO riêng cho phần cứng thật & thử nghiệm lâm sàng
├── tests/                            # Bộ unit/integration tests (pytest)
└── results/                          # Bảng CSV, biểu đồ PNG, model .tflite int8 và OFFLINE_RESEARCH_REPORT.md
```

---

## Hướng dẫn chạy nhanh

### 1. Chạy lại toàn bộ thực nghiệm offline (hoặc từng bước)
```bash
uv sync
uv run python -m research.run_all_experiments
# Hoặc chạy từng module riêng lẻ:
uv run python -m research.cohort
uv run python -m research.preprocess
uv run python -m research.channel_ablation
uv run python -m research.models_ml
uv run python -m research.models_cnn_tflite
uv run python -m research.firmware_sim
uv run python -m research.report_numbers    # sau channel_ablation và models_ml
```
Báo cáo chi tiết các bảng số liệu thật: [results/OFFLINE_RESEARCH_REPORT.md](results/OFFLINE_RESEARCH_REPORT.md).

Tiền xử lý được lưu trong `results/cache/` và tự tính lại khi cấu hình hoặc code tiền xử lý thay đổi.

### 2. Chạy toàn bộ kiểm thử (Python + lõi C++ của firmware)
```bash
uv run pytest -v
```
`tests/test_firmware.py` tự biên dịch lõi firmware bằng `g++` cho cả bản 2 và 4 kênh, kiểm tra các luật an toàn, rồi so đặc trưng và nhãn với code Python.

### 3. Biên dịch & nạp firmware (ESP32-S3)
Đặt mật khẩu Wi-Fi riêng cho găng (ít nhất 8 ký tự). File này không vào git:
```bash
echo 'constexpr char kWifiPass[] = "mat-khau-cua-ban";' > firmware/include/secrets.h
cd firmware
uvx --python 3.12 --from platformio pio run -e glove_2ch              # đợt 1: 1 kênh gấp + 1 kênh duỗi
uvx --python 3.12 --from platformio pio run -e glove_2ch -t upload    # nạp qua USB, KHI CHƯA đeo găng
```
Trước khi cho servo chạy, thay các giá trị `PLACEHOLDERS` trong `firmware/include/config.h` bằng số đo trên bàn thử.

### 4. Dùng găng qua Wi-Fi
Găng tự phát Wi-Fi `REHAB_GLOVE_AP`. Nối máy tính vào mạng đó rồi:
```bash
# Đặt trần lực 6 N và hiệu chuẩn: làm theo lời nhắc Nghỉ / Nắm / Mở (15 giây)
uv run python -m tools.live_diagnostics --mode udp --send "FMAX 6" --send CAL --duration 18 --tag hv01_cal

# Cho phép hỗ trợ và ghi 60 giây
uv run python -m tools.live_diagnostics --mode udp --send RUN --duration 60 --tag hv01_run
```
| Lệnh | Tác dụng |
|---|---|
| `FMAX <N>` | Trần lực, tự kẹp trong 0,5–15 N |
| `ANGLE <độ>` | Trần góc mở, tự kẹp trong 10–85° |
| `CAL` | Dừng hỗ trợ và hiệu chuẩn lại |
| `RUN` | Cho phép hỗ trợ. Chỉ nhận khi đã hiệu chuẩn và nút E-STOP đã nhả |
| `STOP` | Dừng bằng phần mềm (không thay được nút E-STOP) |
| `REP 1` / `REP 0` | Báo một lần tập đạt / không đạt, để giảm / tăng rung gợi ý |

Gói UDP có thể bị mất: sau khi gửi `FMAX`, luôn kiểm tra cột `f_max_n` trong telemetry trước khi gửi `RUN`.

Găng luôn khởi động ở trạng thái dừng. Mọi lỗi (nút E-STOP, đứt dây cảm biến góc, mất EMG quá 250 ms) đều nhả cáp và phải gửi `RUN` lại.

Mỗi lần ghi tạo ba file trong `results/diagnostics/`: `packets_<tag>.jsonl` (gốc), `recording_<tag>.csv` (EMG thô), `telemetry_<tag>.csv` (lực lệnh, góc, trạng thái).

### 5. Chẩn đoán FFT 50 Hz & đối chiếu điện cực
```bash
# Chạy thử không cần mạch:
uv run python -m tools.live_diagnostics --mode mock --duration 6.0 --tag demo_mock

# Ghi có nhãn, thứ tự động tác xáo ngẫu nhiên, 10 lần mỗi động tác:
uv run python -m tools.live_diagnostics --mode udp --tag hv01_dry --cue "$(python3 -c \
  'import random; c=["Rest:5","Grasp:5","Extension:5"]*10; random.shuffle(c); print(",".join(c))')"

# So hai loại điện cực trên cùng vị trí:
uv run python -m tools.compare_electrodes_snr \
  --wet-csv results/diagnostics/recording_hv01_wet.csv --dry-csv results/diagnostics/recording_hv01_dry.csv
```
Một giây đầu sau mỗi lời nhắc được gắn nhãn `Transition` và không tính vào SNR.

---

## TODO chờ phần cứng thật & dữ liệu thực tế

Xem danh sách đầy đủ tại [protocols/hardware_clinical_todo.md](protocols/hardware_clinical_todo.md) (xin IRB trước, mua BOM đợt 1, đo FFT thật khi chạy pin, hiệu chuẩn FSR/góc/lực cáp, đo độ trễ thật, thử nghiệm người khỏe mạnh, rồi pilot bệnh viện).

## Trích dẫn dữ liệu

Ilg J., Oldemeier A.C.R., Fieweger M., Deuschel L., Rieckmann P., Young P., Krause S., Lueth T.C. *PhysioMio: bilateral and longitudinal HD-sEMG dataset of 16 hand gestures from 48 stroke patients.* Scientific Data 13 (2026). <https://www.nature.com/articles/s41597-026-06557-0>
