# HPC-UIT GPU --- README cho Codex sinh Bash/Slurm scripts

> Mục đích: Đây là **specification/prompt context** để Codex (hoặc
> coding agent) viết các Bash script phục vụ lần đầu chạy project AI/ML
> trên GPU của HPC-UIT.
>
> **Ưu tiên tuyệt đối các quy định trong README này. Không tự suy đoán
> cấu hình HPC ngoài những gì được ghi bên dưới.**

------------------------------------------------------------------------

## 1. Kiến trúc và nguyên tắc bắt buộc

HPC-UIT sử dụng **Slurm Workload Manager** để quản lý GPU.

Luồng sử dụng:

``` text
Local machine
  |
  |-- Nếu ngoài mạng UIT: kết nối VPN UIT
  |
  +--> SSH: <username>@hpc.uit.edu.vn
          |
          |  LOGIN NODE
          |  Chỉ dùng để chuẩn bị code/env và submit/monitor job.
          |  KHÔNG chạy workload CPU/GPU trực tiếp tại đây.
          |
          +--> sbatch <script>.sh
                  |
                  +--> Slurm Scheduler
                          |
                          +--> GPU compute node (MIG/H200)
```

### Quy tắc quan trọng

-   Không chạy training/inference/workload GPU trực tiếp trên
    `hpc.uit.edu.vn`.
-   Mọi workload CPU/GPU phải được submit qua Slurm.
-   Chọn partition nhỏ nhất nhưng vẫn đủ cho workload.
-   Nếu chưa biết nhu cầu VRAM, bắt đầu bằng `normal`.
-   Một job chạy tối đa **3 ngày / 72 giờ**.
-   Số job ở trạng thái Submitted/Pending tối đa **50 job/user**.
-   Không tự ý yêu cầu tài nguyên vượt giới hạn partition.

------------------------------------------------------------------------

## 2. SSH

Người dùng đăng nhập bằng:

``` bash
ssh <username>@hpc.uit.edu.vn
```

Nếu ở ngoài mạng UIT, người dùng phải kết nối VPN UIT trước.

**Không hard-code username trong script.** Khi có thể, dùng:

``` bash
$USER
```

------------------------------------------------------------------------

## 3. Storage layout

### Home

``` text
/home/<username>
```

Mục đích: cấu hình và môi trường cá nhân.

Theo bảng storage trong tài liệu, Home có giới hạn **10 GB** và vượt
giới hạn có thể bị khóa quyền chạy job.

> Lưu ý: một phần khác của tài liệu có câu "bảo đảm luôn dưới 15 GB".
> Đây là mâu thuẫn trong tài liệu gốc. Để an toàn, các script do Codex
> tạo phải coi **10 GB là giới hạn cần tuân thủ** và không dùng Home cho
> dữ liệu/project lớn.

### Datastore

``` text
/datastore/<username>
```

Đây là **working directory chính**, dùng cho:

-   datasets
-   source code
-   models
-   checkpoints
-   logs
-   virtual environments

Mọi script được tạo nên ưu tiên `/datastore/$USER`.

Layout đề xuất:

``` text
/datastore/$USER/
├── venv/
├── projects/
│   └── <project-name>/
├── datasets/
├── models/
├── checkpoints/
└── logs/
```

Đây là layout đề xuất để tổ chức công việc; tài liệu HPC chỉ quy định
`/datastore/<username>` là vùng làm việc chính.

### Shared data

``` text
/shared/
```

Dữ liệu do admin cung cấp và **read-only**.

Không tạo script ghi/xóa/sửa dữ liệu trong `/shared/`.

------------------------------------------------------------------------

## 4. GPU partitions

### `small`

``` text
Partition: small
MIG profile: 1g.18gb
VRAM/job: <20 GB
CPU/job maximum: 12
RAM/job maximum: 40 GB
Maximum runtime: 72:00:00
```

GRES:

``` bash
#SBATCH --gres=gpu:1g.18gb:1
```

Dùng cho:

-   debug
-   inference nhỏ
-   model nhẹ
-   thử nghiệm nhanh

### `normal` --- mặc định nên dùng

``` text
Partition: normal
MIG profile: 2g.35gb
VRAM/job: 20–40 GB
CPU/job maximum: 16
RAM/job maximum: 72 GB
Maximum runtime: 72:00:00
```

GRES:

``` bash
#SBATCH --gres=gpu:2g.35gb:1
```

Dùng cho phần lớn workload nghiên cứu AI/ML.

**Nếu chưa biết chọn partition nào, chọn `normal`.**

### `large`

``` text
Partition: large
MIG profile: 3g.71gb
VRAM/job: 40–80 GB
CPU/job maximum: 24
RAM/job maximum: 112 GB
Maximum runtime: 72:00:00
```

GRES:

``` bash
#SBATCH --gres=gpu:3g.71gb:1
```

Chỉ dùng khi:

-   model thực sự lớn;
-   workload vượt khả năng `normal`;
-   đã xác minh cần trên khoảng 35 GB VRAM.

------------------------------------------------------------------------

## 5. Slurm account

Tài liệu sử dụng:

``` bash
#SBATCH --account=uit
```

Có thể kiểm tra account/QOS của user bằng:

``` bash
sacctmgr show user $USER withassoc
```

Không tự thay `--account=uit` bằng account khác nếu người dùng chưa cung
cấp thông tin mới.

------------------------------------------------------------------------

## 6. Trước khi cài PyTorch: probe GPU trước

Đây là máy HPC lần đầu người dùng sử dụng.

**Không tự đoán CUDA version, NVIDIA driver version hoặc PyTorch build
phù hợp.**

Bước đầu tiên nên tạo một Slurm job nhỏ chỉ để kiểm tra GPU.

Tạo:

``` text
probe_gpu.sh
```

Nội dung mong muốn:

``` bash
#!/bin/bash
#SBATCH --job-name=probe_gpu
#SBATCH --output=logs/probe_gpu_%j.out
#SBATCH --error=logs/probe_gpu_%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --gres=gpu:2g.35gb:1

set -euo pipefail

mkdir -p logs

echo "=== HOST ==="
hostname

echo "=== DATE ==="
date

echo "=== NVIDIA-SMI ==="
nvidia-smi
```

Submit:

``` bash
sbatch probe_gpu.sh
```

Theo dõi:

``` bash
squeue -u $USER
```

Xem chi tiết:

``` bash
scontrol show job <JOB_ID>
```

Sau khi job hoàn thành, đọc:

``` bash
cat logs/probe_gpu_<JOB_ID>.out
cat logs/probe_gpu_<JOB_ID>.err
```

**Chỉ sau khi có output `nvidia-smi` mới quyết định cách cài framework
GPU phù hợp.**

------------------------------------------------------------------------

## 7. Python virtual environment

Virtual environment nên đặt trong `/datastore/$USER`, không phụ thuộc
vào Python system.

Ví dụ:

``` bash
cd /datastore/$USER

python3 -m venv venv
source /datastore/$USER/venv/bin/activate

python --version
pip --version
```

Nếu project có `requirements.txt`:

``` bash
pip install -r requirements.txt
```

### Quan trọng

Trong SSH terminal dùng:

``` bash
pip install <package>
```

Không dùng:

``` text
!pip install ...
```

`!pip` là cú pháp thường thấy trong notebook, không phải Bash terminal
thông thường.

### Không cài package lại mỗi job

Không viết Slurm job theo kiểu:

``` bash
pip install torch
pip install transformers
python train.py
```

ở mọi lần chạy, trừ khi người dùng chủ động yêu cầu.

Mô hình mong muốn:

``` text
setup environment một lần
        ↓
cài dependencies một lần
        ↓
mỗi job chỉ activate environment
        ↓
chạy chương trình
```

------------------------------------------------------------------------

## 8. Template Slurm job cho project

Với workload chưa rõ VRAM, dùng `normal`.

Codex có thể sinh script dựa trên template:

``` bash
#!/bin/bash

#SBATCH --job-name=<JOB_NAME>
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:2g.35gb:1

set -euo pipefail

PROJECT_DIR="/datastore/$USER/projects/<PROJECT_NAME>"
VENV_DIR="/datastore/$USER/venv"

mkdir -p "$PROJECT_DIR/logs"
cd "$PROJECT_DIR"

source "$VENV_DIR/bin/activate"

echo "=== JOB INFO ==="
echo "Job ID: ${SLURM_JOB_ID:-unknown}"
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "Project: $PROJECT_DIR"

echo "=== GPU ==="
nvidia-smi

echo "=== PYTHON ==="
which python
python --version

# Sau khi framework đã được cài và xác minh:
# python train.py
```

### Không được tự tăng tài nguyên

Nếu user chưa yêu cầu, mặc định giữ mức nhỏ hợp lý như:

``` bash
--cpus-per-task=4
--mem=4G
--time=01:00:00
```

Các giá trị CPU/RAM trong tài liệu là **mức tối đa**, không phải mức
phải request.

------------------------------------------------------------------------

## 9. Các lệnh Slurm cần hỗ trợ

Submit:

``` bash
sbatch <script_name>.sh
```

Danh sách job của user:

``` bash
squeue -u $USER
```

Trạng thái partition/node:

``` bash
sinfo
```

Chi tiết job:

``` bash
scontrol show job <JOB_ID>
```

Hủy job:

``` bash
scancel <JOB_ID>
```

Xem lịch sử/tài nguyên của job đã hoàn thành:

``` bash
sacct -j <JOB_ID>
```

Kiểm tra account/QOS:

``` bash
sacctmgr show user $USER withassoc
```

------------------------------------------------------------------------

## 10. Logging

Mọi Slurm script nên có:

``` bash
#SBATCH --output=logs/<name>_%j.out
#SBATCH --error=logs/<name>_%j.err
```

và bảo đảm directory tồn tại:

``` bash
mkdir -p logs
```

Sau khi job kết thúc, người dùng phải có thể kiểm tra `.out` và `.err`.

------------------------------------------------------------------------

## 11. Error handling cho Bash scripts

Trừ khi có lý do cụ thể không nên dùng, Bash script nên bắt đầu bằng:

``` bash
set -euo pipefail
```

Các path nên quote:

``` bash
cd "$PROJECT_DIR"
source "$VENV_DIR/bin/activate"
```

Script nên fail rõ ràng nếu môi trường/project không tồn tại, ví dụ:

``` bash
if [[ ! -d "$PROJECT_DIR" ]]; then
    echo "ERROR: Project directory not found: $PROJECT_DIR" >&2
    exit 1
fi

if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
    echo "ERROR: Virtual environment not found: $VENV_DIR" >&2
    exit 1
fi
```

Đây là các biện pháp Bash robustness đề xuất cho script được sinh; chúng
không phải quy định cụ thể được nêu trong tài liệu HPC-UIT.

------------------------------------------------------------------------

## 12. Những điều Codex KHÔNG được tự suy đoán

Tài liệu HPC-UIT **không cung cấp** đầy đủ các thông tin sau:

-   CUDA toolkit version;
-   NVIDIA driver version;
-   phiên bản PyTorch/TensorFlow được khuyến nghị;
-   module environment nào có sẵn (`module load ...`);
-   Conda có được cài sẵn hay không;
-   internet access trên login/compute node;
-   proxy configuration;
-   Python version được hỗ trợ;
-   package manager policy;
-   cách upload/download dữ liệu cụ thể;
-   quota cụ thể của `/datastore`;
-   chính sách interactive GPU job (`srun`, `salloc`);
-   container/Singularity/Apptainer support.

**Không tự bịa các giá trị/lệnh cho các mục trên.**

Nếu cần một trong các thông tin đó, script phải:

1.  kiểm tra khả năng hiện có một cách an toàn; hoặc
2.  yêu cầu người dùng cung cấp output/thông tin trước.

------------------------------------------------------------------------

## 13. Quy trình lần đầu đề xuất

``` text
[1] VPN UIT nếu ở ngoài trường
       ↓
[2] ssh <username>@hpc.uit.edu.vn
       ↓
[3] whoami / pwd
       ↓
[4] sacctmgr show user $USER withassoc
       ↓
[5] sinfo
       ↓
[6] kiểm tra /datastore/$USER
       ↓
[7] submit probe_gpu.sh
       ↓
[8] chờ Slurm cấp GPU
       ↓
[9] lấy output nvidia-smi
       ↓
[10] xác định Python/framework/CUDA compatibility
       ↓
[11] tạo venv trong /datastore/$USER
       ↓
[12] cài dependencies
       ↓
[13] submit một smoke-test GPU job
       ↓
[14] xác minh framework thấy GPU
       ↓
[15] mới submit training thật
```

Không bỏ qua bước probe/smoke-test trong lần setup đầu tiên nếu chưa
biết môi trường GPU.

------------------------------------------------------------------------

## 14. Smoke test sau khi cài PyTorch

Chỉ tạo bước này **sau khi PyTorch đã được cài phù hợp với môi trường
thực tế**.

Ví dụ Python test:

``` python
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("CUDA runtime:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU count:", torch.cuda.device_count())
```

File Slurm chạy smoke test vẫn phải request GPU bằng partition/GRES phù
hợp.

Không dùng kết quả `torch.cuda.is_available()` chạy trên login node để
kết luận GPU compute node có hoạt động hay không.

------------------------------------------------------------------------

## 15. Backup và dữ liệu

Dữ liệu quan trọng phải được người dùng tự backup.

Hệ thống/BQT không chịu trách nhiệm đối với dữ liệu trong trường hợp sự
cố storage bất khả kháng.

Không viết script có hành vi xóa dataset/checkpoint hàng loạt nếu chưa
có xác nhận rõ ràng.

------------------------------------------------------------------------

# Yêu cầu dành cho Codex

Khi được yêu cầu viết Bash cho HPC-UIT:

1.  Đọc README này trước.
2.  Xác định script thuộc loại:
    -   setup/check;
    -   GPU probe;
    -   environment setup;
    -   smoke test;
    -   training;
    -   evaluation/inference;
    -   job monitoring.
3.  Không chạy GPU workload trên login node.
4.  GPU workload phải được submit bằng `sbatch`.
5.  Mặc định dùng partition `normal` khi nhu cầu VRAM chưa rõ.
6.  Dùng đúng mapping:
    -   `small` → `gpu:1g.18gb:1`
    -   `normal` → `gpu:2g.35gb:1`
    -   `large` → `gpu:3g.71gb:1`
7.  Dùng `--account=uit`.
8.  Không vượt CPU/RAM/runtime maximum của partition.
9.  Dùng `/datastore/$USER` cho project, env, model, checkpoint và dữ
    liệu làm việc.
10. Không ghi vào `/shared/`.
11. Tạo `.out` và `.err` logs.
12. Không hard-code username.
13. Không tự đoán CUDA/PyTorch/driver/module configuration.
14. Nếu thiếu thông tin cần thiết, tạo script kiểm tra hoặc yêu cầu
    output thay vì đoán.
15. Script phải dễ đọc, có comment và fail với error message rõ ràng.
16. Với lần chạy đầu, ưu tiên **probe → setup → smoke test → training**,
    không gộp tất cả thành một script khổng lồ.
17. Trước khi đưa lệnh có khả năng xóa/ghi đè dữ liệu, yêu cầu xác nhận.

------------------------------------------------------------------------

# Nguồn

README này được xây dựng từ tài liệu **"HƯỚNG DẪN SỬ DỤNG GPU TỪ TÀI
NGUYÊN HPC-UIT"** do người dùng cung cấp.

Các phần được đánh dấu là "đề xuất" (ví dụ Bash robustness, layout tổ
chức thư mục chi tiết và quy trình probe/smoke-test) là hướng dẫn bổ
sung để coding agent tạo script an toàn, **không phải quy định chính
thức được tài liệu HPC-UIT nêu ra**.
