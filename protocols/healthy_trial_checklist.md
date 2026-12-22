# Biểu Mẫu & Checklist Thử Nghiệm Trên Người Khỏe Mạnh (Giai Đoạn A)

> **TRẠNG THÁI:** Mẫu biểu trống phục vụ giai đoạn kiểm chứng phần cứng thực tế trên **5–10 tình nguyện viên khỏe mạnh** (KHÔNG dùng để suy rộng hiệu quả lâm sàng sang bệnh nhân đột quỵ; tuyệt đối không điền số liệu giả).

---

## 1. Checklist An Toàn Bắt Buộc Trước Khi Đeo Găng Lên Người

Đánh dấu `[x]` toàn bộ các mục dưới đây trước **mỗi** buổi thử. Nếu bất kỳ mục nào chưa đạt, **DỪNG THỬ NGHIỆM**.

- [ ] **Đạo đức:** đã có văn bản chấp thuận của Hội đồng Đạo đức (số: `________`) và người thử **đã ký phiếu đồng thuận**.
- [ ] **Cách ly nguồn điện hoàn toàn:** Găng tay chạy **100% bằng pin Li-ion/pack 5V + BMS**; đã rút hoàn toàn dây USB máy tính và bộ sạc tường.
- [ ] **Truyền dữ liệu không dây:** Dữ liệu về PC qua Wi-Fi UDP (`tools/live_diagnostics.py`).
- [ ] **Kiểm tra nút dừng khẩn cấp (Kill-Switch):** Nhấn thử → nguồn servo **mất điện** (đo bằng đồng hồ) và telemetry có `estop = 1`, `f_target_n = 0`. Rút dây nút dừng cũng phải cho kết quả như vậy.
- [ ] **Đứt dây cảm biến góc:** rút dây cảm biến góc → telemetry có `estop = 1`.
- [ ] **Giới hạn cơ khí cứng:** Xác nhận chặn cơ khí trên puly/khớp ngăn góc duỗi vượt quá giới hạn sinh lý ($\le 85^\circ$).
- [ ] **Trần lực đã đo thật:** Đã đo lực kéo của cáp bằng loadcell/lực kế và lực đo được không vượt $F_{\max}$. Log `f_target_n <= f_max_n` chỉ chứng minh *lệnh* đúng, không chứng minh lực thật.
- [ ] **Cài đặt cho người thử:** Đã đặt $F_{\max}$ và trần góc thoải mái cùng người thử (`FMAX`, `ANGLE`).
- [ ] **Vệ sinh da & điện cực:** Đã lau sạch vùng dán điện cực cẳng tay (cơ gấp FDS/FCR, cơ duỗi EDC, REF ở mỏm trâm trụ/khuỷu tay); kiểm tra không kích ứng da.
- [ ] **Quy trình dừng khẩn:** Người thử biết cách bấm nút dừng bằng tay còn lại hoặc báo dừng ngay nếu thấy đau, căng khớp hoặc khó chịu.

---

## 2. Thông Tin Chung Phiên Thử

| Trường thông tin | Giá trị ghi nhận |
|---|---|
| Mã tình nguyện viên (ID ẩn danh) | `HV-___` |
| Ngày / Giờ thử nghiệm | `____ / ____ / 202_` |
| Tay thử nghiệm (Phải / Trái) | |
| Số văn bản IRB / ngày ký phiếu đồng thuận | |
| Loại điện cực sử dụng (khô SEN0240 / Ag/AgCl) | |
| Thời gian đeo găng & dán điện cực (giây) | |
| Trần lực thoải mái cài đặt $F_{\max}$ (N) | |
| Trần góc duỗi an toàn cài đặt ($\circ$) | |
| `--tag` của file ghi (`packets_<tag>.jsonl`) | |

---

## 3. Bài Test 1 — Giải Mã Ý Định & Độ Trễ Hệ Thống (Mục tiêu < 200 ms)

**Thiết lập:** 10–15 lần lặp mỗi động tác **Nghỉ (Rest) – Nắm (Grasp) – Mở (Extension)** theo cue **xáo ngẫu nhiên thứ tự** trên màn hình (tránh thiên lệch do thứ tự cố định như phát hiện trên PhysioMio). Gửi `CAL` và hiệu chuẩn 15 giây trước khi đo. Lệnh tạo thứ tự ngẫu nhiên có trong README mục 5; nhãn và trạng thái AI nằm trong `telemetry_<tag>.csv` (cột `label`, `ai_state`).

| Lần thử | Cue yêu cầu (Ngẫu nhiên) | Trạng thái AI đoán | Đúng / Sai | Thời điểm phát sEMG $t_0$ (ms) | Thời điểm servo bắt đầu kéo $t_1$ (ms) | Độ trễ $\Delta t = t_1 - t_0$ (ms) | Ghi chú |
|---:|---|---|---|---:|---:|---:|---|
| 1 | | | | | | | |
| 2 | | | | | | | |
| ... | | | | | | | |
| 30 | | | | | | | |

* **Tổng hợp Bài Test 1:**
  * Balanced Accuracy (%): `______`
  * Extension Recall (%): `______`
  * Độ trễ trung vị / P95 (ms): `______ / ______` (Mục tiêu < 200 ms)

---

## 4. Bài Test 2 — Cảm Giác Xúc Giác & Bản Thể Khi Che Mắt (Có Rung vs. Không Rung)

**Thiết lập:** Người thử đeo bịt mắt, so sánh 2 điều kiện **KHÔNG rung phản hồi (Baseline)** và **CÓ rung phản hồi kép (FSR + Góc)** (đảo thứ tự giữa các tình nguyện viên để tránh hiệu ứng học thứ tự).

### 4.1. Khớp lực chạm (3 mức: Nhẹ / Vừa / Mạnh)

| Điều kiện | Mức mục tiêu (N) | Lực đo FSR thực tế (N) | Sai số tuyệt đối $|F - F_{\text{target}}|$ (N) | Ghi chú |
|---|---:|---:|---:|---|
| Không rung | Nhẹ (`___` N) | | | |
| Không rung | Vừa (`___` N) | | | |
| Không rung | Mạnh (`___` N) | | | |
| Có rung | Nhẹ (`___` N) | | | |
| Có rung | Vừa (`___` N) | | | |
| Có rung | Mạnh (`___` N) | | | |

### 4.2. Khớp góc mở bàn tay khi che mắt

| Điều kiện | Góc mục tiêu ($\circ$) | Góc đo thực tế ($\circ$) | Sai số tuyệt đối $|\theta - \theta_{\text{target}}|$ ($\circ$) | Fading gain áp dụng |
|---|---:|---:|---:|---:|
| Không rung | `___°` | | | `N/A` |
| Có rung (full) | `___°` | | | `1.00` |
| Có rung (faded) | `___°` | | | `____` |

---

## 5. Bài Test 3 — Độ Ổn Định, An Toàn Khóa Lực & So Sánh Điện Cực

### 5.1. An toàn & Độ bền pin (30–45 phút liên tục)

| Hạng mục kiểm chứng | Kết quả (Đạt / Không đạt) | Số liệu đo thực tế / Ghi chú |
|---|---|---|
| Chạy pin liên tục 30–45 phút không sụt áp/reset MCU | | Điện áp đầu/cuối: `___ V → ___ V` |
| Nút dừng khẩn cấp cắt nguồn servo tức thời | | Thời gian ngắt: `___ ms` |
| Thử gồng/giật mạnh cố ý: **lực đo bằng loadcell** không vượt $F_{\max}$ | | `max(lực đo) = ___ N`, `max(f_target_n) = ___ N`, `F_max = ___ N` |
| Kiểm tra da sau khi tháo điện cực (đỏ/rát/hằn) | | |

### 5.2. So sánh điện cực dán Ag/AgCl vs. điện cực khô SEN0240 (tùy chọn)

SEN0240 dùng điện cực khô gắn liền. Muốn so với Ag/AgCl cần thêm một module nhận điện cực dán (ví dụ OpenBCI Cyton ở đợt 2).

Thu 2 file CSV chuẩn cùng vị trí cơ gấp/duỗi và chạy `uv run python -m tools.compare_electrodes_snr --wet-csv <ag.csv> --dry-csv <kho.csv>`:

| Chỉ số | Ag/AgCl | Điện cực khô | Chênh lệch (khô − Ag/AgCl) |
|---|---:|---:|---:|
| SNR cơ gấp (dB) | | | |
| SNR cơ duỗi (dB) | | | |
| Tỷ lệ nhiễu 50 Hz thô (%) | | | |
| Mức nền khi nghỉ sau lọc (µV RMS) | | | |
| Tỷ lệ trôi tần số thấp < 20 Hz (%) | | | |
| Balanced Accuracy 3 lớp (%) | | | |
| Đánh giá thoải mái & dễ đeo (Likert 1–5) | | | |
