# Tạo project riêng và chạy GPU trên HPC UIT

Hướng dẫn dành cho project mới, dùng tài khoản `phuocnth`, venv và model cache đã có. Ví dụ tên project là **`my_hpc_project`**; đổi tên này nhất quán nếu cần. Thư mục mới nằm riêng với `qwen_graph_builder`.

Các dòng có nhãn **Windows / PowerShell** chạy trên máy cá nhân. Các dòng **HPC / Bash** chạy sau khi SSH. Không dán lẫn hai loại lệnh.

## 1. SSH từ máy cá nhân

**Windows / PowerShell:**

```powershell
ssh -i "$env:USERPROFILE\.ssh\id_ed25519" phuocnth@hpc.uit.edu.vn
```

Nếu dùng **CMD**, dùng cú pháp này thay cho lệnh PowerShell:

```cmd
ssh -i "%USERPROFILE%\.ssh\id_ed25519" phuocnth@hpc.uit.edu.vn
```

Nhập passphrase khi được hỏi. Máy đang dùng phải có SSH key tương ứng tại đường dẫn trên và được phép truy cập HPC; cùng câu lệnh không tự cấp quyền cho máy khác. Nếu timeout, kiểm tra VPN/mạng truy cập HPC trước. Không gửi private key hoặc passphrase qua README/chat/repo.

## 2. Tạo thư mục mới trên HPC

**HPC / Bash:**

```bash
mkdir -p /datastore/$USER/projects/my_hpc_project
cd /datastore/$USER/projects/my_hpc_project
mkdir -p scripts logs outputs
pwd
```

Đường dẫn mong đợi:

```text
/datastore/phuocnth/projects/my_hpc_project
```

Cấu trúc đề xuất:

```text
my_hpc_project/
├── main.py              # code của project mới
├── data/                # dữ liệu của project mới
├── scripts/run_gpu.sh   # script Slurm tạo ở bước 5
├── logs/                # stdout/stderr theo job ID
└── outputs/             # kết quả theo job ID
```

## 3. Chép code từ máy cá nhân

Gõ `exit` để thoát SSH, hoặc mở một tab PowerShell khác. Ví dụ code project mới đang ở `E:\my_hpc_project`.

**Windows / PowerShell:**

```powershell
E:
cd E:\my_hpc_project
Get-Location
Get-ChildItem
scp -i "$env:USERPROFILE\.ssh\id_ed25519" .\main.py phuocnth@hpc.uit.edu.vn:/datastore/phuocnth/projects/my_hpc_project/
```

Nếu project có thư mục `data`, chép riêng:

```powershell
scp -i "$env:USERPROFILE\.ssh\id_ed25519" -r .\data phuocnth@hpc.uit.edu.vn:/datastore/phuocnth/projects/my_hpc_project/
```

Chép thêm các package/config mà `main.py` cần bằng cách tương tự. Chờ `scp` thành công trước khi submit. Không chép `.env`, venv Windows hoặc SSH key lên project.

SSH lại:

```powershell
ssh -i "$env:USERPROFILE\.ssh\id_ed25519" phuocnth@hpc.uit.edu.vn
```

## 4. Dùng venv và cache có sẵn

**HPC / Bash:**

```bash
source /datastore/$USER/venv/bin/activate
export HF_HOME="/datastore/$USER/models/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
cd /datastore/$USER/projects/my_hpc_project
mkdir -p logs outputs "$HF_HUB_CACHE" "$HF_XET_CACHE"
which python
which pip
echo "HF_HOME=$HF_HOME"
echo "HF_HUB_CACHE=$HF_HUB_CACHE"
ls -lah "$HF_HUB_CACHE"
ls -lah main.py
```

`python` và `pip` phải thuộc `/datastore/phuocnth/venv/bin/`. Hub cache phải là `/datastore/phuocnth/models/huggingface/hub`.

- Không tạo lại venv cũ. Không cài lại requirements nếu dependencies không đổi.
- Venv này được dùng chung dưới cùng tài khoản. Nếu project mới cần phiên bản package khác, tạo **venv riêng cho project**, không nâng/hạ package trong venv chung; sau đó đổi dòng `source` trong script Slurm.
- Model đã cache sẽ được Hugging Face dùng lại. File chưa có sẽ tải vào cache trên khi code tải model, nếu compute node có mạng và tài khoản có quyền với model đó.
- Dùng `cache_dir=os.environ["HF_HUB_CACHE"]` nếu code truyền `cache_dir` vào `from_pretrained`. Đường dẫn `cache_dir` khác sẽ ghi đè lựa chọn này. Không bật offline/local-files-only nếu muốn tự tải phần còn thiếu.
- Cache dùng chung không phải output của project; không xóa model cache để dọn project riêng.

Không chạy inference/training hoặc kiểm tra CUDA trực tiếp trên login node. Phần GPU bên dưới chạy qua Slurm.

## 5. Tạo script Slurm: một job, một GPU

**HPC / Bash**, dán nguyên khối này một lần:

```bash
cd /datastore/$USER/projects/my_hpc_project
mkdir -p scripts logs outputs
cat > scripts/run_gpu.sh <<'BASH'
#!/usr/bin/env bash
#SBATCH --job-name=my_project
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script from the project root}"
source /datastore/$USER/venv/bin/activate
export HF_HOME="/datastore/$USER/models/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OUTPUT_DIR="$PWD/outputs/$SLURM_JOB_ID"
mkdir -p "$OUTPUT_DIR" "$HF_HUB_CACHE" "$HF_XET_CACHE"

echo "Job=$SLURM_JOB_ID Host=$(hostname) Project=$PWD"
echo "HF_HOME=$HF_HOME"
echo "HF_HUB_CACHE=$HF_HUB_CACHE"
echo "OUTPUT_DIR=$OUTPUT_DIR"
which python
nvidia-smi
test -f main.py

# Thay lệnh này bằng entrypoint/arguments thật của project nếu cần.
python -u main.py

echo "Completed job=$SLURM_JOB_ID"
BASH
```

Resource request trên lấy từ cấu hình đã dùng trong project hiện tại: partition `normal`, account `uit`, GPU slice `2g.35gb:1`. Khả năng cấp phát còn phụ thuộc quota/queue hiện tại; nếu Slurm từ chối resource thì kiểm tra thông báo lỗi, không submit lặp.

`python -u main.py` là entrypoint ví dụ. Nếu project dùng `python -m package.train ...`, sửa dòng đó trước khi submit. Script **không tự biết** các tham số hoặc cách lưu checkpoint của code khác.

### Code phải lưu kết quả ra file

Script đã đặt biến `OUTPUT_DIR` riêng theo job ID. Trong Python, dùng nó để lưu prediction, metrics hoặc checkpoint. Ví dụ tích hợp vào code:

```python
import json
import os
from pathlib import Path

output_dir = Path(os.environ["OUTPUT_DIR"])
output_dir.mkdir(parents=True, exist_ok=True)

# predictions và metrics là kết quả thực do code của project tạo ra.
(output_dir / "predictions.json").write_text(
    json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8"
)
(output_dir / "metrics.json").write_text(
    json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
)
```

Đây là đoạn tích hợp, không phải chương trình độc lập: thay bằng biến kết quả thật. Nếu chạy lâu, lưu prediction/checkpoint định kỳ để vẫn giữ tiến độ khi hết time limit hoặc job lỗi. `print()` chỉ vào log, không thay thế file kết quả.

## 6. Submit đúng một lần

**HPC / Bash:**

```bash
cd /datastore/$USER/projects/my_hpc_project
mkdir -p logs outputs
bash -n scripts/run_gpu.sh
sbatch scripts/run_gpu.sh
```

`bash -n` chỉ kiểm tra cú pháp Bash, không kiểm tra model, dependencies hoặc resource Slurm. Chỉ submit khi bước đó không báo lỗi.

Slurm sẽ trả `Submitted batch job <ID>`. Ghi lại ID này. **Không có array**, một lần `sbatch` chỉ submit một job. Nếu muốn chạy nhiều thí nghiệm trong một job, đặt các lệnh Python tuần tự trong script và ghi mỗi thí nghiệm vào output riêng.

Nếu terminal chưa in gì, kiểm tra queue từ tab SSH khác trước khi submit thêm:

```bash
squeue -u "$USER"
```

Tài khoản dùng chung nên queue có thể chứa job của người khác. Chỉ quản lý ID do chính lần submit của mình tạo ra.

## 7. Xem trạng thái, log và kết quả

Ví dụ ID Slurm trả về là **4567**; thay bằng ID thật trong mọi lệnh dưới đây.

```bash
squeue -j 4567
tail -n 30 -f logs/my_project_4567.out
```

`Ctrl+C` thoát xem log, không hủy job. Xem lỗi bằng:

```bash
tail -n 50 logs/my_project_4567.err
```

| Trạng thái | Ý nghĩa |
|---|---|
| `PD` | Đang chờ tài nguyên/quota, chưa chạy code |
| `R` | Job đang chạy; xem log để biết đến bước nào |
| `CG` | Đang thu dọn tài nguyên, chưa biến mất ngay |

Không còn trong `squeue` chưa chắc đã thành công. Xem lịch sử:

```bash
sacct -j 4567 --format=JobID,JobName,State,ExitCode,Elapsed
ls -lah outputs/4567
```

`COMPLETED` và `ExitCode 0:0` cho biết chương trình kết thúc thành công theo Slurm; vẫn kiểm tra file prediction/metrics theo yêu cầu project. `FAILED`, `OUT_OF_MEMORY` hoặc `TIMEOUT` cần đọc log và điều chỉnh nguyên nhân trước khi chạy lại.

## 8. Hủy đúng job của mình

```bash
scancel 4567
squeue -j 4567
```

Chỉ dùng ID mình đã submit và muốn dừng. **Không dùng `scancel -u "$USER"`** vì mọi người đang dùng cùng tài khoản. Job pending hay running đều có thể hủy theo ID; `CG` sau khi hủy là quá trình thu dọn.

## 9. Thoát SSH hoặc tắt máy cá nhân

Sau khi Slurm đã xác nhận nhận job, có thể `exit`, đóng terminal hoặc tắt máy cá nhân. Job chạy trên HPC và log/output đã ghi trên `/datastore` vẫn còn. Đừng tắt máy giữa lúc `scp` chưa xong.

Lần sau vào lại bằng đúng lệnh:

```powershell
ssh -i "$env:USERPROFILE\.ssh\id_ed25519" phuocnth@hpc.uit.edu.vn
```

Rồi trên HPC:

```bash
cd /datastore/$USER/projects/my_hpc_project
squeue -u "$USER"
```

## 10. Kéo output về Windows

**Windows / PowerShell**, không chạy trong phiên Bash SSH:

```powershell
E:
cd E:\my_hpc_project
New-Item -ItemType Directory -Force .\results_hpc | Out-Null
scp -i "$env:USERPROFILE\.ssh\id_ed25519" -r phuocnth@hpc.uit.edu.vn:/datastore/phuocnth/projects/my_hpc_project/outputs/4567 .\results_hpc\
scp -i "$env:USERPROFILE\.ssh\id_ed25519" phuocnth@hpc.uit.edu.vn:/datastore/phuocnth/projects/my_hpc_project/logs/my_project_4567.out .\results_hpc\
scp -i "$env:USERPROFILE\.ssh\id_ed25519" phuocnth@hpc.uit.edu.vn:/datastore/phuocnth/projects/my_hpc_project/logs/my_project_4567.err .\results_hpc\
```

Thay `4567` bằng ID thật. Không cần kéo model cache hoặc venv về máy cá nhân.
