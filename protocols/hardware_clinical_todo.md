# Danh Mục TODO — Các Hạng Mục BẮT BUỘC Chờ Phần Cứng Thật & Dữ Liệu Thực Tế

> **NGUYÊN TẮC KHOA HỌC:** Toàn bộ các hạng mục dưới đây **CHƯA THỂ hoàn thành hoặc kết luận** trong giai đoạn offline. Tuyệt đối **KHÔNG** điền số liệu ước đoán thành số đo thật, và **KHÔNG** suy rộng kết quả offline PhysioMio hay kiểm thử mô phỏng C++ thành bằng chứng lâm sàng trên bệnh nhân.

---

## TODO 0 — Đạo Đức Nghiên Cứu (IRB): PHẢI XONG TRƯỚC khi đeo găng lên bất kỳ ai
- [ ] Hỏi Hội đồng Đạo đức: đề tài thuộc diện nào, và **phần phân tích offline trên PhysioMio** cần văn bản gì. PhysioMio Data Use Agreement yêu cầu nghiên cứu được hội đồng đạo đức chấp thuận.
- [ ] Nộp đề cương cho **cả hai giai đoạn: người khỏe mạnh và bệnh nhân**, kèm phiếu đồng thuận (Informed Consent) riêng cho từng nhóm.
- [ ] Phối hợp bác sĩ / KTV Phục hồi chức năng chốt tiêu chí chọn bệnh nhân theo **FMA-UE (0–66) lâm sàng thật** và tiêu chí dừng tập (đau, chóng mặt, tăng co cứng đột ngột).
- [ ] Ghi ngày xóa bản sao PhysioMio và `results/cache/` khi kết thúc đề tài.

## TODO 1 — Mua Sắm & Lắp Mạch Đợt 1 (5–8 triệu VNĐ)
- [ ] 1× ESP32-S3 DevKitC-1; 2× DFRobot/OYMotion SEN0240 (**tránh AD8232**); 2× FSR402; 1× cảm biến góc (biến trở/encoder mini); 2× LRA + DRV2605L; 1× servo DS3218/DS3225; dây cáp PE + găng vải + in 3D; pin Li-ion 2S + BMS; nút dừng khẩn cấp loại thường đóng (NC).
- [ ] **Nguồn servo:** pin 2S đầy là 8,4 V. Kiểm tra điện áp tối đa của servo và dùng mạch hạ áp (BEC) khoảng 6 V, dòng đủ cho lúc servo kẹt.
- [ ] **Nút E-STOP có hai tiếp điểm:** một tiếp điểm **cắt nguồn servo**, một tiếp điểm NC nối GPIO15 xuống GND. Chỉ báo cho firmware là chưa đủ, vì servo số có thể giữ nguyên vị trí khi mất xung.
- [ ] **Hai DRV2605L trùng địa chỉ I2C 0x5A:** nối vào hai bus riêng (GPIO 8/9 và 13/14).
- [ ] **Cảm biến góc:** thêm điện trở kéo xuống 100 kΩ ở chân GPIO7 để dây đứt đọc ra 0 V và firmware dừng.
- [ ] Tách nguồn servo khỏi nguồn 3,3 V của module EMG/ADC, tụ decoupling, đi mass hình sao.
- [ ] Ghi BOM thực tế và hóa đơn. Việc tối ưu giá để sau khi có kết quả thử nghiệm.

## TODO 2 — Đo Phổ FFT Thật & Kiểm Tra Nhiễu 50 Hz (Chạy Pin 100%, Ngắt USB)
- [ ] Nạp firmware (README mục 3), rồi chạy hoàn toàn bằng pin.
- [ ] Đặt hai module SEN0240 lên bụng cơ gấp (FDS/FCR) và cơ duỗi (EDC), dọc theo sợi cơ.
- [ ] Ghi `--mode udp --tag bench_real_v1 --cue Rest:5,Grasp:5,Extension:5` để đo phổ FFT thật.
- [ ] Đạt khi: biên độ gồng cơ tăng rõ so với lúc nghỉ, đỉnh 50 Hz không áp đảo, ADC không bị cắt đỉnh, `lost_samples_pct` dưới 1%.

## TODO 3 — Hiệu Chuẩn Cảm Biến, Lực & Đo Độ Trễ
- [ ] **FSR402:** hiệu chuẩn bằng quả cân/lực kế 0–15 N, thay `kFsrNewtonPerMv` trong `firmware/include/config.h`.
- [ ] **Góc:** hiệu chuẩn theo goniometer (0° nắm → 85° mở), thay `kAngleMvClosed`, `kAngleMvOpen`. Chặn cơ khí phải khớp `kAngleMaxAbsHardLimitDeg`.
- [ ] **Servo:** đo độ rộng xung khi cáp chùng (0°) và khi mở hết (85°), thay `kServoUsClosed`, `kServoUsOpen`. Làm khi **chưa** nối găng vào tay người.
- [ ] **Lực kéo thật:** firmware chỉ biết *lệnh* lực, suy ra từ độ cứng cáp `kCableStiffnessNPerDeg`. Gắn loadcell/lực kế vào cáp, đo lực thật ở nhiều mức lệnh, và đặt hằng số này **bằng hoặc cao hơn** độ cứng đo được. Đạt khi lực đo được không vượt F_max ở mọi mức.
- [ ] **LRA:** tính `RATED_VOLTAGE` và `OD_CLAMP` theo datasheet của LRA đã mua, sửa trong `startHaptic()`.
- [ ] Đo thời gian suy luận thật của LDA bằng `esp_timer_get_time()`. (1D-CNN mới có file `.tflite`, chưa tích hợp vào firmware.)
- [ ] Đo **độ trễ end-to-end** (EMG bắt đầu → servo bắt đầu kéo) bằng oscilloscope / logic analyzer. Mô phỏng PhysioMio, bản 2 kênh (`results/firmware_simulation.csv`): thuật toán mất trung vị 115 ms, P90 175 ms, **chưa tính servo**; 10,5% lượt không nhận ra ý định mở trong 1 giây; khi đang nghỉ, găng hỗ trợ nhầm khoảng 8% thời gian. Vì vậy `< 200 ms` là mục tiêu cần kiểm chứng, chưa phải kết quả.

## TODO 4 — Thử Nghiệm Trên Người Khỏe Mạnh (5–10 Người, sau khi có IRB)
- [ ] Mỗi người ký phiếu đồng thuận, rồi làm theo `healthy_trial_checklist.md` với thứ tự động tác **xáo ngẫu nhiên**:
  - **Bài test 1:** Độ chính xác 3 lớp và độ trễ thật.
  - **Bài test 2 (Che mắt):** So sánh sai số khớp lực (3 mức) và khớp góc giữa **CÓ** và **KHÔNG** có rung phản hồi.
  - **Bài test 3 (Ổn định, an toàn):** Chạy pin 30–45 phút; thử nút dừng khẩn cấp; đo lực kéo thật bằng loadcell; so điện cực khô SEN0240 với Ag/AgCl nếu có module nhận điện cực dán.

## TODO 5 — Pilot Tại Bệnh Viện (sau khi TODO 0–4 đạt)
- [ ] Buổi tập 20–25 phút/bệnh nhân: ghi thời gian đeo/tháo, độ chính xác sau hiệu chuẩn, sai số khớp lực/góc, tỷ lệ đồng co gấp–duỗi, an toàn da, thang hài lòng Likert/SUS, và thang cảm giác chuẩn trước–sau (Semmes-Weinstein Monofilament / Nottingham Sensory Assessment nếu có).
