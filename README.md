# Multi-band Dual-axis Liquid U-Net (MBDA)

Code cho đề cương *"Liquid U-Net đa dải tần và hai trục: Kiến trúc lai CNN–LNN cho bài toán tách nguồn âm nhạc"*. Mở rộng Liquid U-Net của paper cũ từ tách giọng hát sang 4 nguồn trên MUSDB18-HQ, thêm vài block lấy từ `lrf-research-mss`.

## Kiến trúc

```
mixture -> STFT -> log(1+|X|) -> CNN encoder (4 mức, dùng chung) -> bottleneck CNN
    -> MBDA: chia 16 dải -> 2 x [ Temporal BiCfC (trong từng dải) || Frequency BiCfC (giữa các dải) -> cổng hợp nhất ]
    -> ghép dải + residual -> decoder -> 4 mask -> nhân |X|, pha của mixture -> iSTFT
```

| Đề cương | Trong code | Khóa config (`configs/base.yaml`) |
|---|---|---|
| Multi-band | `BandSplit`: mỗi dải có LayerNorm + Linear riêng | `model.bottleneck.bands` |
| Dual-axis | `DualAxisLayer`: hai nhánh song song + `Fusion` | `axes`, `mode`, `fusion` |
| BiCfC | `CfC`, khớp `ncps` (có test) | `cell` |
| Bốn decoder độc lập | `decoder.type: independent` | `model.decoder` |
| Một conditioned decoder | embedding hoặc one-hot, đưa vào bằng FiLM hoặc concat | `type: conditioned`, `cond`, `inject` |
| Loss | mask + spectral + trọng số đa nhiệm (DWA) + mixture consistency | `loss` |
| Chia 80 / 20 / 50 | 14 bài valid chính thức + 6 bài chọn ngẫu nhiên cố định | `configs/splits.yaml` |
| SDR, SIR, SAR, ISR, L1, tham số, bộ nhớ, thời gian | `mbda/evaluate.py` (BSSEval v4) | `test` |

### Block lấy từ LRF

| Block | Trong LRF | Ở đây | Mặc định |
|---|---|---|---|
| Thang ERB | vị trí các bộ lọc | mép các dải: dải thấp hẹp, dải cao rộng | bật |
| Hằng số thời gian "lỏng" τ | τ của resonator, do controller điều khiển quanh τ₀ vật lý | τ của cổng CfC theo từng dải, điều khiển bởi trạng thái, khởi tạo đúng bằng τ₀ | bật |
| Mask softmax | tổng các nguồn bằng mixture | `model.mask: softmax` | tắt, là một ablation |
| Instantaneous frequency | đầu vào controller | kênh đầu vào thêm (độ lệch pha giữa hai khung) | tắt, là một ablation |
| Remix, gain, config một nguồn, MLflow, resume | | `data.py`, `config.py`, `tracking.py`, `resume.py` | bật |

Không lấy filterbank gammatone và controller causal của LRF, vì chúng thay STFT và chạy theo từng mẫu, không ghép được vào U-Net hai chiều.

`ab_no_lrf` tắt cả hai block bật sẵn, tức là đúng đề cương gốc. So `mbda_4dec` với nó cho biết phần mượn từ LRF có ích hay không.

## Các thí nghiệm

```
configs/exp/
  core/       mbda_4dec  mbda_cond  liquid_unet  lstm_unet  unet
  ablation/   ab_no_multiband  ab_time_only  ab_freq_only  ab_lstm  ab_no_mixcons  ab_no_cond
  lrf/        ab_no_lrf  ab_tau_fixed  ab_tau_static  ab_uniform_bands  ab_softmax_mask  ab_ifeat
  extra/      cond_onehot  cond_concat  ab_sequential  ab_fusion_concat  ab_equal_weights
```

Tên thư mục chính là nhóm. Mỗi file chỉ ghi phần khác với config cha. `bash script/run.sh --list` in từng config kèm mô tả.

**Config nào đã train, config nào chưa:** `python -m mbda.status`, hoặc mở nhánh `results` trên GitHub (README ở đó là cùng bảng này). Cell 1 trên Kaggle và cuối mỗi session cũng in ra.

```
core: mô hình đề xuất và các đối chứng  (1/5 xong)
  [x] mbda_4dec_s0     xong            (đã train và test)
  [~] mbda_cond_s0     đang dở 45%     (chạy lại cùng lệnh để tiếp tục)
  [ ] liquid_unet_s0   chưa train
  [!] lstm_unet_s0     LỖI, xem log.csv (hoặc tab errors trên Google Sheet)
```

| Nhóm | Run | Trả lời câu hỏi |
|---|---|---|
| `core` (5) | `mbda_4dec`, `mbda_cond`, `liquid_unet` (paper cũ), `lstm_unet`, `unet` | Mô hình đề xuất so với đối chứng, 4 decoder so với conditioned |
| `ablation` (6) | `ab_no_multiband`, `ab_time_only`, `ab_freq_only`, `ab_lstm`, `ab_no_mixcons`, `ab_no_cond` | Từng thành phần của đề cương (Nội dung 7) |
| `lrf` (6) | `ab_no_lrf`, `ab_tau_fixed`, `ab_tau_static`, `ab_uniform_bands`, `ab_softmax_mask`, `ab_ifeat` | Từng block mượn từ LRF |
| `extra` (5) | `cond_onehot`, `cond_concat`, `ab_sequential`, `ab_fusion_concat`, `ab_equal_weights` | Lựa chọn thiết kế, chạy nếu còn quota |

Hai điểm cần hiểu đúng khi viết paper:
- `ab_lstm` đổi BiCfC thành LSTM nên mất luôn τ. Muốn tách riêng tác dụng của *cell*, so nó với `ab_tau_fixed`.
- `ab_no_cond` là một decoder xuất 4 mask cùng lúc. Conditioned decoder mà bỏ điều kiện thì 4 nguồn sẽ cho ra kết quả y hệt nhau, nên không thể ablation theo nghĩa đen.

## Cài một lần

| Biến ở cell 1 | Để làm gì | Lấy ở đâu |
|---|---|---|
| `DAGSHUB_USER`, `DAGSHUB_TOKEN` | Đường cong và điểm số lên MLflow, trực tiếp | dagshub.com → Settings → Tokens |
| `GITHUB_TOKEN` | Nhánh `results`, checkpoint, file cho paper | GitHub → Settings → Developer settings → Fine-grained tokens: chỉ repo này, **Contents: Read and write** |
| `SHEET_URL` | Từng mốc step, metrics và lỗi lên Google Sheet | xem dưới |
| `OVERLEAF_TOKEN`, `OVERLEAF_PROJECT_ID` | Bảng và hình vào Overleaf | Overleaf → Account settings → Git integration (tính năng **trả phí**) |

Biến nào trống thì phần đó tự tắt, train vẫn chạy. Muốn session sau chạy tiếp được thì cần `GITHUB_TOKEN` hoặc DagsHub.

**GitHub:** code ở https://github.com/tuananhpa/MultiBand-LNN. Không commit token: repo public thì ai cũng đọc được. Trong `kaggle/` git chỉ nhận `run.ipynb`; các notebook khác (có ghi token) tự bỏ qua.

**MLflow:** vào experiment `liquid-unet` tại https://dagshub.com/c1khoa/LRF-Research-MSS.mlflow. Đổi server hoặc tên ở mục `mlflow` trong `configs/base.yaml`.

**Google Sheet:**
1. Tạo một Google Sheet trống → Extensions → Apps Script → xóa code có sẵn, dán toàn bộ `script/google_sheet.gs` → Save.
2. Deploy → New deployment → loại **Web app**, *Execute as*: **Me**, *Who has access*: **Anyone** → Deploy → cho phép truy cập.
3. Chép URL kết thúc bằng `/exec` vào `SHEET_URL`. URL này là bí mật: ai có nó đều ghi được vào sheet (không đọc được).

## Chạy trên Kaggle: 2 lệnh

Settings: GPU T4 x2, Internet On, Add Input dataset MUSDB18-HQ (`anhkhoacs/musicdb18-hq`). Notebook sẵn: `kaggle/run.ipynb`. Đừng Share/Publish notebook có ghi token.

```python
import os
os.environ["DAGSHUB_USER"] = "c1khoa"
os.environ["DAGSHUB_TOKEN"] = ""
os.environ["GITHUB_TOKEN"] = ""            # kết quả + checkpoint về repo của bạn
os.environ["SHEET_URL"] = ""               # Google Sheet: URL /exec của script/google_sheet.gs
os.environ["OVERLEAF_TOKEN"] = ""          # tùy chọn
os.environ["OVERLEAF_PROJECT_ID"] = ""     # tùy chọn
!git clone -q https://github.com/tuananhpa/MultiBand-LNN.git /kaggle/working/MultiBand-LNN || git -C /kaggle/working/MultiBand-LNN pull -q
!bash /kaggle/working/MultiBand-LNN/script/setup_kaggle.sh
assert _exit_code == 0, "setup lỗi: đọc dòng ✗ ở trên"
```

```python
!bash /kaggle/working/MultiBand-LNN/script/run.sh --platform kaggle --model mbda_4dec --seed 0 --name mbda_4dec_s0
assert _exit_code == 0, "có run bị lỗi: xem dòng FAILED ở trên"
```

Session nào cũng chạy lại đúng hai cell đó: run dở thì tiếp tục, run xong thì dừng. Cell 2 có thể là:

```bash
R=/kaggle/working/MultiBand-LNN/script/run.sh
bash $R --platform kaggle --model mbda_4dec,mbda_cond --seed 0      # 2 model, mỗi GPU một model
bash $R --platform kaggle --model liquid_unet,lstm_unet,unet,ab_no_lrf --seed 0    # các baseline để so sánh
bash $R --platform kaggle --group core --seed 0                     # cả nhóm, tự chia 2 GPU
bash $R --platform kaggle --group ablation --seed 0 --shard 1/2     # 4 run cùng lúc: notebook kia chạy --shard 2/2
bash $R --compare                                                   # bảng so sánh điểm test của mọi run đã xong
bash $R --platform kaggle --group ablation --seed 0
bash $R --platform kaggle --group lrf --seed 0
bash $R --platform kaggle --model mbda_4dec,ab_no_lrf --seed 1,2    # thêm seed, bảng tự lấy trung bình
bash $R --platform kaggle --model mbda_4dec --seed 0 --name mbda_1layer_s0 -- --set model.bottleneck.layers=1 --set valid.select=vocals
```

- Một lệnh với **một** model chỉ dùng một trong hai GPU; truyền hai model hoặc một nhóm để dùng cả hai.
- **Chạy song song:** mỗi GPU một run, nên một session T4 x2 chạy 2 run cùng lúc. Không nhét được 2 run vào một T4: `mbda_4dec` đã dùng 8.7 GB, `mbda_cond` 12.2 GB trên 15 GB. Mỗi run mất khoảng 4 đến 4.5 giờ kể cả test.
- **Thêm session (notebook Kaggle thứ hai, Colab):** chạy y hệt lệnh đó, cùng `DAGSHUB_USER`/`DAGSHUB_TOKEN`. Session nào bắt đầu một run thì giữ chỗ run đó trên MLflow server (`mbda/claims.py`), session kia tự lấy run kế tiếp. Session chết thì sau 15 phút run được nhả ra. Không có DagsHub thì hai bên không thấy nhau: phải tự chia bằng `--shard 1/2` và `--shard 2/2`, hoặc ghi model khác nhau. Trên Colab phải tự có MUSDB18-HQ và đặt `MUSDB_ROOT`; `setup_kaggle.sh` chỉ tự tìm dữ liệu trong `/kaggle/input`.
- **Cell 2 dừng sau một hai phút:** nếu in `KHÔNG CÓ GÌ ĐỂ TRAIN` thì các config đó đã xong từ trước, chọn config khác. Các dòng `mistune`, `nbconvert`, `SyntaxWarning` ở cuối log là của Kaggle khi xuất notebook, không phải lỗi. Run hỏng thì cell báo đỏ và có dòng `FAILED`.
- Tên `<model>_s<seed>` là các run vào bảng paper, nên không cho `--set model.*` hay `loss.*` dưới tên đó. Thử nghiệm riêng thì đặt `--name` khác; kết quả hiện ở `results/README.md`.
- Đổi công thức train (`--set train.steps=8000`) thì phải đổi cho mọi run được so sánh. Runner từ chối chạy tiếp checkpoint của config khác, và bảng đánh dấu † nếu hai run không cùng điều kiện.

Trên máy riêng: `bash script/run.sh --model mbda_4dec --seed 0 --data <thư mục MUSDB18-HQ>`. Test: `python -m pytest -q tests` (cần thêm `pytest`, `ncps`).

## Kết quả tự cập nhật

```
Kaggle --(mỗi 30 phút và sau mỗi run)--> GitHub, nhánh `results`: README.md (tiến độ), log.csv, runs/, paper/
       --(khi bảng hoặc hình thay đổi)--> Overleaf, thư mục generated/
       --(mỗi 5 epoch và khi tạm dừng)--> GitHub, release `checkpoints`: checkpoint mới nhất của từng run
       --(mỗi epoch)--------------------> MLflow: đường cong, điểm test, log, config
       --(mỗi phút)---------------------> Google Sheet: step, metrics, lỗi
```

### Nhật ký: log.csv và Google Sheet

Mỗi run có `runs/<run>/log.csv`; file gộp mọi run là `log.csv` trên nhánh `results`. Google Sheet nhận đúng các dòng đó, chia ba tab:

| Tab | Nội dung |
|---|---|
| `status` | mỗi run một dòng: trạng thái, step, valid SDR tốt nhất, test SDR |
| `log` | mọi dòng của log.csv |
| `errors` | chỉ cảnh báo và lỗi; `message` có traceback |

Cột `kind`: `start`, `resume`, `pause`, `trained`, `step` (mỗi 50 step), `epoch` (loss trung bình + valid SDR), `test_track`, `test`, `warning`, `error`. SDR ở dòng `epoch` là SDR toàn đoạn 60 giây, còn ở `test_track` và `test` là BSSEval v4, nên không so trực tiếp hai loại với nhau. Mất mạng thì dòng chờ gửi lại, còn CSV luôn đủ. Giờ ghi theo giờ Việt Nam.

Repo public thì checkpoint trong release cũng public.

Trong paper chỉ cần `\input{generated/macros.tex}`, `\input{generated/table_main.tex}`, và viết số bằng `\mbda{mbda_4dec}{SDR.avg}` (mẫu: `paper/example.tex`). Run chưa xong hiện `--` hoặc `??`. Đừng sửa tay trong `generated/`, sẽ bị ghi đè.

Lấy kết quả về máy: `python -m mbda.sync pull` (repo public thì không cần token).

## Xem bằng MLflow trên máy (khi không dùng DagsHub)

Chạy trong thư mục clone của repo. Lần đầu tạo môi trường riêng (không cần torch):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install mlflow matplotlib pyyaml requests
```

Mỗi lần xem:

```powershell
.venv\Scripts\python -m mbda.mlflow_ui
```

rồi mở http://127.0.0.1:5000. Lệnh này lấy kết quả từ nhánh `results` đưa vào [MLflow](https://github.com/mlflow/mlflow) trên máy: config, đường cong train/valid, điểm test của mọi run từ mọi session. Để mở thì cứ 5 phút tự cập nhật một lần; Kaggle gửi số mới mỗi 30 phút. Lọc theo nhóm bằng `tags.group = 'ablation'`.

Có MLflow server riêng mà Kaggle vào được thì đặt `MLFLOW_TRACKING_URI` (và `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`), bỏ trống hai biến DagsHub.

## Giới hạn

- Audio mono (trung bình L/R) như paper cũ, nên điểm không so trực tiếp được với các bài báo báo cáo trên stereo. `audio.channels: 2` chạy stereo.
- `base_ch` là 32 (paper cũ 64) để đủ quota cho toàn bộ ablation. Mọi run, kể cả đối chứng, dùng chung giá trị này.
- Ở bottleneck một bin rộng khoảng 344 Hz, nên 10 dải ERB đầu chỉ rộng một bin.
- Mặc định một seed. p-value (Wilcoxon, hiệu chỉnh Holm) đo độ ổn định theo bài hát, không đo theo seed.
