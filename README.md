# replace_PID_by_RL_for_drone

Bộ điều khiển **học tăng cường (PPO)** ra lệnh **trực tiếp cho 4 động cơ** quadcopter, thay thế toàn bộ chuỗi PID cascade (vị trí → góc → tốc độ góc → bộ trộn). Huấn luyện bằng Python (Stable-Baselines3), tích hợp vào **MATLAB và Simulink**, so sánh trực tiếp với một PID cascade đã được tối ưu tự động.

![RL vs PID – waypoints](results/matlab/waypoints.png)

## Kết quả chính

Chính sách cuối đạt tiêu chí "ỔN" trên cả 6 bài kiểm tra:
- **Không lật hay phân kỳ lần nào**, kể cả 64 lần khởi tạo ngẫu nhiên với góc nghiêng tới khoảng 45°.
- **Sai số vị trí xác lập dưới 0,1 m** và roll/pitch xác lập ≈ 0°.
- **Tín hiệu động cơ mượt.**

| Kịch bản | Bộ đk | Sai số xác lập [m] | RMSE [m] | T. gian xác lập [s] | Vọt lố [m] |
|---|---|---|---|---|---|
| Cất cánh + treo | PID | 0,0000 | 0,206 | 1,04 | 0,092 |
| | **RL** | 0,0021 | **0,175** | **0,71** | **0,000** |
| Waypoints (20 s) | PID | 0,0021 | 0,489 | 1,58 | 0,036 |
| | **RL** | 0,0085 | 0,517 | **1,20** | **0,016** |
| Khôi phục nghiêng 30°/−25° | PID | 0,0009 | 0,237 | 1,20 | 0,000 |
| | **RL** | 0,0042 | **0,206** | **1,01** | 0,004 |
| Gió giật 1,17 N | PID | 0,0000 | 0,051 | – | – |
| | **RL** | 0,0058 | **0,041** | – | – |
| Sai lệch mô hình (+10 % khối lượng, gió đều) | PID | 0,0421 | 0,044 | – | – |
| | **RL** | **0,0181** | **0,021** | – | – |
| Khởi tạo ngẫu nhiên (64 lần, 0 lần lật) | PID | 0,0012 | 0,370 | 1,71 | 0,044 |
| | **RL** | 0,0079 | **0,322** | **1,18** | **0,019** |

- **RL tốt hơn:**
  - Xác lập nhanh hơn 16–32 %.
  - Vọt lố nhỏ hơn.
  - RMSE thấp hơn ở 5/6 bài.
  - Khi mô hình sai lệch, sai số chỉ bằng ~43 % của PID.
  - Ít bão hòa động cơ khi đổi điểm đặt.
- **PID tốt hơn:**
  - Chính xác tĩnh hơn vài mm.
  - Giữ yaw tuyệt đối, trong khi RL lệch khoảng 1° ở bài waypoints.
- **Điểm yếu còn lại của RL:** roll/pitch dao động nhẹ ±1–3° và tắt dần trong khoảng 3 s sau mỗi lần đổi điểm đặt.
- **Kiểm chứng chéo:** quỹ đạo MATLAB lệch Python dưới 3·10⁻⁸ m; Simulink trùng tuyệt đối với script MATLAB.

![Hoạt cảnh 3D: khôi phục nghiêng](results/animation/tilt_recovery_simulink.gif)

## Cách hoạt động

```
điểm đặt p*(t) ─► quan sát o_t (28 chiều) ─► MLP 128-128 tanh ─► a_t ∈ [-1,1]⁴
                                                                    │
                       u_i = clip(u_hover + 0.6·a_i, 0, 1)  ◄───────┘
                                    │
                                    ▼
                quadcopter 6-DOF (RK4 200 Hz, trễ động cơ 20 ms) ─► trạng thái
```

- **Mô hình:**
  - Thân cứng 6 bậc tự do dùng quaternion, cấu hình X, thứ tự động cơ kiểu PX4.
  - Khung cỡ F450: 1 kg, tay đòn 0,225 m, lực đẩy tối đa 6 N mỗi động cơ.
  - Thông số nằm trong [config/quad_params.json](config/quad_params.json).
- **Quan sát:**
  - Sai số vị trí ở hai độ phân giải (thô và tinh).
  - Vận tốc, ma trận quay R (9 phần tử), tốc độ góc.
  - Hành động ở bước trước.
  - Tích phân sai số vị trí, giúp triệt tiêu nhiễu hằng như gió hoặc sai khối lượng.
- **Hàm thưởng:**
  - Thưởng sống sót.
  - Phạt sai số vị trí, cộng thêm thưởng chính xác ở mức centimét.
  - Phạt vận tốc, độ nghiêng, sai lệch yaw và tốc độ góc.
  - Phạt độ thay đổi lệnh giữa hai bước liên tiếp, cho động cơ chạy mượt.
  - Phạt −50 khi lật.
  - Trọng số nằm trong [config/rl_config.json](config/rl_config.json).
- **Huấn luyện:**
  - PPO với GAE, 64 drone chạy song song, 30 triệu bước, khoảng 53 phút trên CPU.
  - Ngẫu nhiên hóa khối lượng (±12 %), lực đẩy (±5 %) và gió (0,6 N).
  - Cứ mỗi 1 triệu bước tự chấm điểm và giữ lại checkpoint tốt nhất (bản cuối: 19 triệu bước).
- **PID đối chứng:**
  - Cascade 4 tầng, có chống bão hòa tích phân.
  - Độ lợi được tối ưu tự động bằng Nelder–Mead ([python/tune_pid.py](python/tune_pid.py)).

Chi tiết đầy đủ ở [REPORT.md](REPORT.md) và trong bài báo khoa học [paper/main.pdf](paper/main.pdf).

## Yêu cầu

- Python 3.10+
- MATLAB R2025b, có Simulink. Không cần toolbox nào khác, vì mạng nơ-ron chạy bằng MATLAB thuần.
- Windows PowerShell để dùng script một lệnh.
- Không bắt buộc: MiKTeX hoặc TeX Live để biên dịch bài báo.

```powershell
pip install -r requirements.txt
```

## Chạy nhanh

Kiểm tra lại toàn bộ bằng một lệnh, mất khoảng 3 phút và dùng model đã huấn luyện sẵn. Lệnh này chạy đánh giá Python, script so sánh MATLAB và mô hình Simulink:

```powershell
powershell -ExecutionPolicy Bypass -File run_all.ps1
```

Huấn luyện lại từ đầu (khoảng 1 giờ trên CPU). Lệnh này **ghi đè** `config/pid_gains.json`, `models/final/` và `models/export/`:

```powershell
powershell -ExecutionPolicy Bypass -File run_all.ps1 -Retrain
```

Nếu MATLAB không cài ở `C:\Program Files\MATLAB\MATLAB\R2025b`, thêm `-Matlab "<đường dẫn>\matlab.exe"`.

### Từng bước bằng Python (chạy trong thư mục `python/`)

```powershell
python tune_pid.py                                   # tối ưu độ lợi PID -> config/pid_gains.json
python -u train.py --run final --steps 30e6 --eval_every 1e6 --env_cfg ..\config\rl_config.json
python export_policy.py --model ..\models\final\best.zip   # -> models/export (.mat, .onnx)
python evaluate.py                                   # RL vs PID, đồ thị + bảng -> results/python
python plot_training.py                              # đường cong huấn luyện -> results/training_curves.png
```

## Xem mô phỏng trong MATLAB / Simulink

```matlab
% So sánh 5 kịch bản, vẽ đồ thị, đối chiếu với Python
cd matlab
T = run_comparison;

% Mô hình Simulink: chọn kịch bản rồi bấm Run (Scope tự mở, chạy theo thời gian thực)
cd simulink
scen_id = 2;      % 1 takeoff_hover, 2 waypoints, 3 tilt_recovery, 4 wind_gust, 5 model_mismatch
open_system('quad_rl_vs_pid')
% ... sau khi chạy xong: hoạt cảnh 3D từ kết quả Simulink
animate_quad(out)

% Hoạt cảnh 3D trực tiếp (không cần Simulink), có thể lưu video
cd ..
animate_quad('tilt_recovery', 'Speed', 0.5)
animate_quad('waypoints', 'Save', 'waypoints.mp4')   % -> results/animation/
```

Model Simulink có 3 Scope, mỗi Scope đặt RL và PID chồng lên nhau để so sánh:
- **Position:** vị trí x, y, z.
- **Attitude:** roll, pitch, yaw.
- **Motors:** 4 lệnh động cơ.

## Cấu trúc thư mục

```
├── run_all.ps1            # 1 lệnh kiểm tra lại toàn bộ (-Retrain để huấn luyện lại)
├── REPORT.md              # báo cáo kỹ thuật chi tiết
├── requirements.txt
├── config/                # quad_params.json (vật lý), pid_gains.json, rl_config.json (môi trường + reward)
├── python/
│   ├── quadrl/            # dynamics.py, pid.py, env.py (MDP/reward), scenarios.py, evaluation.py
│   └── tune_pid.py, train.py, export_policy.py, evaluate.py, plot_training.py
├── matlab/                # mô hình, PID, policy RL, run_comparison.m, animate_quad.m
│   └── simulink/          # quad_rl_vs_pid.slx + build/run scripts
├── models/
│   ├── final/             # checkpoint cuối (v2 @ 19M bước)
│   ├── export/            # policy_weights.mat (MATLAB), policy.onnx, policy_sb3.zip
│   └── v1/, v2/           # checkpoint + lịch sử đánh giá của 2 lượt huấn luyện
├── results/               # đồ thị (python/, matlab/, simulink/), hoạt cảnh (animation/), training_curves.png
└── paper/                 # bài báo LaTeX (main.tex, refs.bib, main.pdf, build.ps1)
```


## Giới hạn

- **Chỉ mới kiểm chứng trong mô phỏng.** Mô hình chưa có nhiễu cảm biến, độ trễ đo, hiệu ứng gần mặt đất hay cản bậc hai, và trạng thái được giả định đo hoàn hảo.
- **Thông số drone là giả định** theo khung F450. Khi có số đo thật, sửa `config/quad_params.json` rồi chạy `run_all.ps1 -Retrain`.
- **Yaw chỉ được giữ ở 0°.** Muốn bám một góc yaw tùy ý thì cần đưa yaw đặt vào quan sát.
