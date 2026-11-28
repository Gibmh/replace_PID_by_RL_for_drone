# RL điều khiển trực tiếp 4 motor quadcopter thay PID — Báo cáo

> Trạng thái: **ĐẠT tiêu chí "ỔN"** ở cả 6 bài test (Python), kết quả MATLAB và Simulink trùng khớp với Python.
> Ngày: 2026-11-28 · Máy: Windows 11, i5-12500H (CPU), MATLAB R2025b, Python 3.10.

## 1. Chạy kiểm tra lại bằng 1 lệnh

```powershell
powershell -ExecutionPolicy Bypass -File D:\RL\run_all.ps1
```

Lệnh này dùng model đã huấn luyện sẵn và làm 3 việc:
1. Đánh giá RL vs PID trên Python, in bảng số liệu và kết luận ỔN / KHÔNG ỔN.
2. Chạy script MATLAB `run_comparison` để vẽ đồ thị và đối chiếu quỹ đạo với Python.
3. Build và chạy mô hình Simulink `quad_rl_vs_pid.slx`.

Mất khoảng 3 phút.

Để tinh chỉnh lại PID và huấn luyện lại từ đầu (khoảng 1 giờ trên CPU), thêm `-Retrain`. Lưu ý: tùy chọn này **ghi đè** `config/pid_gains.json`, `models/final/` và `models/export/`.

## 2. Kiến trúc đã chọn

| Hạng mục | Lựa chọn | Lý do |
|---|---|---|
| Nơi huấn luyện | Python: Gymnasium API + Stable-Baselines3 PPO + PyTorch (CPU) | Không có GPU CUDA cho torch (RTX 2050, torch bản CPU). Môi trường numpy được vector hóa, chạy 64 drone song song, đạt khoảng 9k bước/s kể cả cập nhật PPO. 30 triệu bước mất khoảng 55 phút. |
| Tích hợp MATLAB | Xuất trọng số actor ra `.mat`, forward pass viết bằng MATLAB thuần (`rl_policy_step.m`). Kèm thêm `policy.onnx`. | Máy chưa cài gói *Deep Learning Toolbox Converter for ONNX* nên `importNetworkFromONNX` không dùng được. Cách forward thuần không phụ thuộc toolbox nào và cho kết quả trùng bit (sai lệch ~1e-8 m do float32). Nếu sau này cài gói ONNX, `rl_load_policy.m` sẽ tự import thêm. |
| Thuật toán | **PPO** (on-policy, điều khiển liên tục) | Ổn định, dễ chạy song song nhiều env. SAC cũng được, nhưng PPO hội tụ rất nhanh ở bài toán này: đạt chuẩn sau khoảng 2–5 triệu bước. |
| Mô hình | 6-DOF thân cứng, quaternion, RK4 200 Hz, điều khiển 100 Hz, motor có trễ bậc 1 | Dùng chung một file thông số `config/quad_params.json` cho Python và MATLAB. |

### 2.1 Mô hình quadcopter (`config/quad_params.json`)

Thông số tự chọn theo chuẩn khung F450 cỡ trung (người dùng không cung cấp).

| Thông số | Giá trị |
|---|---|
| Khối lượng | 1.0 kg |
| Tay đòn | 0.225 m (cấu hình **X**) |
| Quán tính | Ixx = Iyy = 0.0082, Izz = 0.0149 kg·m² |
| Lực đẩy tối đa mỗi motor | 6 N (tỉ lệ đẩy/trọng lượng ≈ 2.45) |
| Hệ số lực đẩy | kf = 1.2e-5 N/(rad/s)² → ω_max ≈ 707 rad/s ≈ 6750 RPM |
| Tỉ số mô-men/lực đẩy | 0.016 m |
| Hằng số thời gian motor | 20 ms |
| Cản tuyến tính | [0.10, 0.10, 0.15] N·s/m |

- **Hệ trục:** thế giới ENU (z hướng lên), thân FLU.
- **Thứ tự motor kiểu PX4:** M1 trước-phải (CCW), M2 sau-trái (CCW), M3 trước-trái (CW), M4 sau-phải (CW).
- **Đầu vào:** 4 lệnh motor `u ∈ [0,1]`, lực đẩy đặt `T = u·T_max`.
- **Trạng thái:** 17 phần tử, gồm p(3), v(3), quaternion(4), ω thân(3) và lực đẩy thực của 4 motor (4).
- **Mặt đất:** sàn cứng ở z = 0, cho phép cất cánh từ đất.

### 2.2 PID baseline (`python/quadrl/pid.py`, `matlab/pid_step.m`)

Cấu trúc cascade: vị trí (PID + chống bão hòa tích phân theo vùng) → vector lực đẩy → góc đặt (giới hạn nghiêng 30°) → vòng góc (P) → vòng tốc độ góc (PID) → bộ trộn đảo (mixer⁻¹) → 4 motor.

Độ lợi được **tự tinh chỉnh bằng Nelder-Mead** (`tune_pid.py`, 250 vòng lặp) trên các kịch bản waypoint, khôi phục nghiêng và gió giật. Kết quả lưu ở `config/pid_gains.json`. Sau tinh chỉnh, PID là một mốc **rất mạnh**: sai số xác lập khoảng 0.002 m.

## 3. Thiết kế môi trường RL (bản cuối: v2)

**Action (4 chiều):** `a ∈ [-1,1]⁴`, sau đó `u_i = clip(u_hover + 0.6·a_i, 0, 1)` với `u_hover = 0.409`. Policy ra lệnh **trực tiếp cho từng motor**; không có mixer hay vòng điều khiển trong nào.

**Observation (28 chiều)**, đã chuẩn hóa về khoảng ±1:

| Thành phần | Số chiều | Cách chuẩn hóa |
|---|---|---|
| Sai số vị trí thô | 3 | giới hạn chuẩn ở 2 m, chia 2 |
| Sai số vị trí tinh | 3 | `clip(e/0.3)`, cho độ phân giải cm gần điểm đặt |
| Vận tốc | 3 | chia 2 |
| Ma trận quay R | 9 | không cần (tránh suy biến Euler) |
| Tốc độ góc | 3 | chia 5 |
| Action bước trước | 4 | — |
| Tích phân sai số vị trí | 3 | tích phân có điều kiện trong vùng ±0.5 m, giới hạn ±1 |

Thành phần tích phân sai số là thay đổi quan trọng của v2: nó giúp triệt tiêu lệch tĩnh khi khối lượng hoặc gió khác so với mô hình.

**Reward cho mỗi bước 10 ms:**

```
r = 3.0                                  (thưởng sống sót)
  − 1.0·‖e_p‖ + 0.5·exp(−‖e_p‖/0.05)     (giữ đúng vị trí + thưởng chính xác cm)
  − 0.1·‖v‖                               (giảm vọt lố)
  − 1.0·(roll² + pitch²)                  (phạt nghiêng)
  − 1.0·|yaw|                             (giữ hướng)
  − 0.02·‖ω‖²                             (phạt quay nhanh)
  − 0.5·‖a_t − a_{t−1}‖²                  (độ mượt 4 motor, chống rung)
  − 0.02·‖a‖²                             (tiết kiệm, quanh hover)
  − 50 khi lật (|roll| hoặc |pitch| > 80°) hoặc lệch > 4 m  → kết thúc episode
```

**Phân bố huấn luyện** (episode dài 6 s):
- 20% số episode cất cánh từ mặt đất; số còn lại khởi tạo trên không với lệch ±1.5 m, nghiêng ±30°, yaw ±60°, vận tốc ±1 m/s, tốc độ góc ±2 rad/s.
- 50% số episode đổi điểm đặt giữa chừng (bước nhảy ±1.5 m).
- Ngẫu nhiên hóa miền: khối lượng ±12%, lực đẩy từng motor ±5%, gió không đổi ±0.6 N.

**Siêu tham số PPO:**

| Tham số | Giá trị |
|---|---|
| Số env song song × n_steps | 64 × 256 |
| batch | 4096 |
| epochs | 10 |
| γ / λ (GAE) | 0.99 / 0.95 |
| learning rate | 3e-4, giảm tuyến tính |
| clip | 0.2 |
| Mạng actor | [128, 128] tanh |
| Mạng critic | [256, 256] tanh |
| log_std khởi tạo | −1.6 |
| VecNormalize | chỉ chuẩn hóa reward |
| Tổng số bước | 30 triệu (53 phút) |

Script chấm điểm định kỳ mỗi 1 triệu bước và tự giữ checkpoint tốt nhất. Bản cuối là checkpoint ở **19 triệu bước** (`models/final/best.zip`).

## 4. Vòng lặp tự đánh giá và tinh chỉnh (Giai đoạn 3)

**Tiêu chí "ỔN"** được kiểm tra tự động trong `python/quadrl/evaluation.py`:

| Tiêu chí | Ngưỡng |
|---|---|
| Lật / phân kỳ | 0 lần trong mọi bài test, kể cả 64 lần khởi tạo ngẫu nhiên |
| Sai số vị trí xác lập | < 0.1 m |
| roll/pitch xác lập | < 2° |
| yaw xác lập | < 2° |
| \|Δu\| trung bình mỗi bước | < 0.01 (motor mượt) |

Bài sai lệch mô hình được miễn tiêu chí roll/pitch: gió đều *bắt buộc* drone nghiêng atan(0.5/(1.1·9.81)) ≈ 2.65° để cân bằng, PID cũng phải như vậy.

| Lần | Vấn đề phát hiện | Nguyên nhân | Cách sửa |
|---|---|---|---|
| smoke | Độ dài episode giảm 124 → 36 bước, gần như mọi episode đều rơi | Reward mỗi bước âm, nên kết thúc sớm (rơi) lại "có lợi" cho agent | Tăng thưởng sống sót 1.5 → 3.0, phạt rơi 20 → 50, giảm nhiễu khám phá (log_std −1 → −1.6) |
| v1 | Đạt chuẩn từ 2 triệu bước, sai số xác lập 0.004 m. Nhưng một checkpoint trung gian lệch **yaw 4.6°**, và khi sai lệch mô hình thì lệch 0.04 m | Trọng số yaw (0.2) quá nhỏ; policy không có bộ nhớ nên không bù được nhiễu hằng | Thêm tiêu chí yaw < 2° và kịch bản `model_mismatch` |
| v2 | — | — | Thêm tích phân sai số vào observation, tăng w_yaw lên 1.0, ngẫu nhiên hóa mạnh hơn. Kết quả: đạt chuẩn ở 23/31 lần đánh giá, bản tốt nhất ở 19 triệu bước |

v1 cũng đạt chuẩn khi chấm lại theo tiêu chí mới (score 2.67). Mình vẫn chọn v2 (score 2.75) vì v2 **bền hơn khi mô hình sai lệch**: 0.018 m so với 0.040 m của v1. Đây là tình huống gần với drone thật nhất.

Đường cong huấn luyện: `results/training_curves.png`.

## 5. Kết quả so sánh RL vs PID

Số liệu lấy từ `results/matlab/metrics_matlab.csv`, trùng với bản Python. Dòng khởi tạo ngẫu nhiên lấy từ Python, 64 lần chạy.

| Kịch bản | Bộ đk | Lật | Sai số xác lập [m] | RMSE vị trí [m] | t xác lập (<0.1 m) [s] | Vọt lố [m] | Nghiêng max [°] | Yaw xác lập [°] | \|Δu\| TB |
|---|---|---|---|---|---|---|---|---|---|
| Cất cánh + hover | PID | 0 | 0.0000 | 0.206 | 1.04 | 0.092 | 0.0 | 0.00 | 0.0004 |
| | **RL** | 0 | 0.0021 | **0.175** | **0.71** | **0.000** | 2.8 | 0.01 | 0.0015 |
| Waypoints (4 điểm, 20 s) | PID | 0 | 0.0021 | 0.489 | 1.58 | 0.036 | 36.7 | 0.01 | 0.0035 |
| | **RL** | 0 | 0.0085 | 0.517 | **1.20** | **0.016** | **30.5** | 1.05 | **0.0027** |
| Khôi phục nghiêng 30°/−25° + quay | PID | 0 | 0.0009 | 0.237 | 1.20 | 0.000 | 42.0 | 0.25 | 0.0021 |
| | **RL** | 0 | 0.0042 | **0.206** | **1.01** | 0.004 | 44.0 | 0.80 | **0.0020** |
| Gió giật 1.17 N (2–5 s) | PID | 0 | 0.0000 | 0.051 | 0 | 0 | 9.5 | 0.00 | 0.0001 |
| | **RL** | 0 | 0.0058 | **0.041** | 0 | 0 | 10.9 | 0.56 | 0.0003 |
| Sai lệch mô hình (+10% khối lượng, gió đều 0.5 N) | PID | 0 | 0.0421 | 0.044 | 0 | 0 | 3.6 | 0.00 | 0.0001 |
| | **RL** | 0 | **0.0181** | **0.021** | 0 | 0 | 4.7 | 0.23 | 0.0002 |
| Khởi tạo ngẫu nhiên (64 lần) | PID | 0/64 | 0.0012 | 0.370 | 1.71 | 0.044 | 64.3 | 0.34 | 0.0024 |
| | **RL** | 0/64 | 0.0079 | **0.322** | **1.18** | **0.019** | 61.1 | 0.71 | **0.0019** |

**Nhận xét:**
- **RL tốt hơn PID ở:**
  - Tốc độ xác lập: nhanh hơn 16–32% ở mọi bài có bước nhảy.
  - Vọt lố: nhỏ hơn, đặc biệt trục z khi cất cánh và khi lên/xuống độ cao (xem đồ thị z).
  - RMSE vị trí: tốt hơn ở 5/6 bài.
  - Độ bền khi mô hình sai lệch: sai số chỉ bằng ~43% của PID.
  - Tín hiệu motor: PID bị **bão hòa 0↔1** mỗi lần đổi điểm đặt, còn RL ít bão hòa hơn và \|Δu\| trung bình thấp hơn ở các bài có thao tác lớn (waypoints, khôi phục nghiêng, khởi tạo ngẫu nhiên).
- **PID tốt hơn RL ở:**
  - Độ chính xác tĩnh tuyệt đối: ~0.001 m so với ~0.002–0.009 m (cả hai đều nhỏ hơn 0.1 m rất nhiều).
  - Yaw xác lập: PID ≈ 0°, RL lệch khoảng 1° khi bay waypoint.
  - Độ "êm" lúc hover tĩnh hoặc nhiễu nhỏ (cất cánh, gió, sai lệch mô hình): \|Δu\| của PID nhỏ hơn.
- **Điểm yếu còn lại của RL** (thấy rõ trên đồ thị roll/pitch): sau mỗi lần đổi điểm đặt có **dao động nhỏ ±1–3° tần số khoảng 1 Hz, tắt dần trong khoảng 3 s**; yaw trôi nhẹ khoảng 1°. Không ảnh hưởng tới tiêu chí, nhưng nếu muốn mượt hơn có thể tăng `w_rate` hoặc `w_smooth`, hoặc thêm phạt sai số yaw dạng bình phương.

**Kết luận:** RL đạt tiêu chí "ỔN" và **tương đương hoặc tốt hơn PID** về hiệu năng động và độ bền. Bù lại, độ chính xác tĩnh kém PID vài mm.

## 6. Tích hợp MATLAB / Simulink

| File | Chức năng |
|---|---|
| `matlab/quad_step.m` | Mô hình 6-DOF RK4, bản sao chính xác `dynamics.py` |
| `matlab/pid_step.m` | PID cascade (đọc `config/pid_gains.json`) |
| `matlab/rl_load_policy.m`, `rl_policy_step.m` | Nạp `models/export/policy_weights.mat`, dựng observation, forward MLP tanh → 4 motor |
| `matlab/run_comparison.m` | Chạy 5 kịch bản × 2 bộ điều khiển, vẽ đồ thị so sánh, xuất `metrics_matlab.csv`, **đối chiếu quỹ đạo với Python** |
| `matlab/simulink/build_simulink_model.m` | Tạo `quad_rl_vs_pid.slx` bằng code (Clock → Reference → [RL \| PID] Controller → Quadcopter 6DOF → Unit Delay), bộ giải fixed-step 0.01 s |
| `matlab/simulink/run_simulink.m` | Mô phỏng Simulink (chọn kịch bản qua `scen_id`) và vẽ `results/simulink/*.png` |
| `matlab/simulink/sl_init.m` | InitFcn của model: đọc `scen_id`, tạo `x0`/`Tsim`, reset trạng thái bộ điều khiển → chỉ cần bấm Run |
| `matlab/animate_quad.m` | Hoạt cảnh 3D hai drone PID và RL bay cạnh nhau (cánh quạt đổi màu theo lệnh motor, kèm biểu đồ cột 4 motor), xuất được `.mp4`/`.gif` |

**Xem mô phỏng trực quan:**

```matlab
% Cách 1: mở model, bấm Run (Scope tự mở, chạy theo thời gian thực)
cd D:\RL\matlab\simulink
scen_id = 2;                 % 1 takeoff_hover, 2 waypoints, 3 tilt_recovery, 4 wind_gust, 5 model_mismatch
open_system('quad_rl_vs_pid')   % rồi bấm Run
animate_quad(out)            % sau khi chạy xong: hoạt cảnh 3D từ kết quả Simulink

% Cách 2: hoạt cảnh 3D trực tiếp từ script MATLAB
cd D:\RL\matlab
animate_quad('tilt_recovery')                      % 'Speed', 0.5 để chạy chậm
animate_quad('waypoints', 'Save', 'waypoints.mp4') % lưu video vào results/animation/
```

Model có 3 Scope, trên mỗi đồ thị là RL và PID chồng lên nhau:
- **Position:** x, y, z, kèm điểm đặt.
- **Attitude:** roll, pitch, yaw theo độ.
- **Motors:** 4 lệnh motor của RL và 4 lệnh của PID.

Các khối MATLAB Function trong Simulink gọi các hàm `.m` ở trên qua `coder.extrinsic`, nên chạy ở chế độ Normal. Nếu muốn sinh code nhúng, cần chuyển trọng số thành hằng số qua `coder.load`.

**Kiểm chứng:**

| So sánh | Sai lệch quỹ đạo lớn nhất |
|---|---|
| MATLAB vs Python, PID | ~1e-16 m |
| MATLAB vs Python, RL | ~3e-8 m (float32) |
| Simulink vs script MATLAB | **0** |
| ONNX / numpy / SB3 (khi export) | < 6e-7 |

## 7. Đồ thị (thư mục `results/`)

- `matlab/<kịch bản>.png`: đồ thị so sánh từ MATLAB gồm x/y/z, roll/pitch/yaw, 4 motor PID, 4 motor RL và quỹ đạo 3D.
- `python/<kịch bản>.png`: bản tương tự từ Python, kèm đồ thị sai số |e| trên thang log.
- `simulink/waypoints_simulink.png`: kết quả từ mô hình Simulink.
- `animation/waypoints.mp4`, `animation/tilt_recovery_simulink.gif`: hoạt cảnh 3D RL vs PID.
- `training_curves.png`: reward, tỉ lệ rơi, sai số xác lập và độ mượt motor theo số bước huấn luyện (v1 và v2).

## 8. Cấu trúc mã nguồn

```
D:\RL
├── run_all.ps1              # 1 lệnh kiểm tra lại toàn bộ (thêm -Retrain để huấn luyện lại)
├── REPORT.md, requirements.txt
├── config/                  # quad_params.json (vật lý), pid_gains.json, rl_config.json (env/reward bản cuối)
├── python/
│   ├── quadrl/dynamics.py   # 6-DOF vector hóa (numpy, RK4)
│   ├── quadrl/pid.py        # PID cascade
│   ├── quadrl/env.py        # VecEnv RL (SB3), observation/action/reward
│   ├── quadrl/scenarios.py  # kịch bản test + metric
│   ├── quadrl/evaluation.py # tiêu chí "ỔN", chấm điểm
│   ├── tune_pid.py, train.py, export_policy.py, evaluate.py, plot_training.py
├── matlab/                  # mô hình, PID, policy RL, run_comparison, simulink/
├── models/final/            # checkpoint cuối (v2 @ 19M) + config
├── models/export/           # policy_weights.mat (MATLAB), policy.onnx, policy_sb3.zip
├── models/v1, v2/           # toàn bộ checkpoint + eval_history.jsonl của 2 lượt huấn luyện
└── results/                 # đồ thị + bảng số liệu
```

## 9. Giới hạn và hướng tiếp theo

- **Mô hình vật lý đơn giản hóa:** chưa có hiệu ứng gần mặt đất, cản bậc hai hay độ trễ cảm biến; trạng thái được giả định đo hoàn hảo. Trước khi đưa lên drone thật nên thêm nhiễu cảm biến, độ trễ và ngẫu nhiên hóa `tau_m` khi huấn luyện.
- **Yaw** mới chỉ được giữ ở 0°; nếu cần bám yaw tùy ý, hãy thêm yaw đặt vào observation.
- Thông số drone là giả định. Khi có số đo thật, chỉ cần sửa `config/quad_params.json`, rồi chạy `run_all.ps1 -Retrain`.
