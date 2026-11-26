# Chạy các baseline prompting

Runner mặc định dùng Qwen2.5-7B-Instruct 4-bit trên một GPU, giải mã greedy.
Ma trận chính gồm P0 zero-shot direct, P1 few-shot direct với sáu mẫu train cố
định, P2 free rationale và P3 structured rationale. `P0_comment` và `P3_comment`
chạy cùng các ID để đo ảnh hưởng của việc bỏ ngữ cảnh.

## Chuẩn bị dữ liệu và xem prompt trên PowerShell

```powershell
E:
cd E:\qwen_graph_builder
. .\scripts\env.ps1
# Chạy một lần khi chưa có export.
python -B -m data_curation.task_c_data
python -B -m data_curation.task_c_data --verify
python -B -m baseline.runner --preview-id SAMPLE_ID --mode zero_structured
```

Thay `SAMPLE_ID` bằng ID val/test trong manifest local. Thêm
`--context comment_only` để xem bản chỉ có comment. Dùng chín file raw đã chốt
theo [hướng dẫn dữ liệu](../data/raw_data/README.md).

## Một Slurm job trên HPC

Từ PowerShell, kết nối bằng key đã dùng cho project:

```powershell
ssh -i "$env:USERPROFILE\.ssh\id_ed25519" phuocnth@hpc.uit.edu.vn
```

Trong checkout phiên bản mới trên HPC, đặt dữ liệu đã được cấp quyền trong
`data/raw_data/`. Tạo export bằng lệnh CPU nhẹ rồi chạy kiểm tra kỹ thuật nhỏ:

```bash
cd /datastore/$USER/projects/qwen_graph_builder
source /datastore/$USER/venv/bin/activate
source scripts/env.sh
# Chạy một lần nếu chưa có export trên HPC.
python -B -m data_curation.task_c_data
python -B -m data_curation.task_c_data --verify
mkdir -p logs
sbatch scripts/run_baselines.sh --out runs/first_baselines_smoke --limit-per-language 2
```

Khi smoke chạy ổn, bỏ `--limit-per-language` và dùng thư mục mới:

```bash
sbatch scripts/run_baselines.sh --out runs/first_baselines_val
```

Mỗi lần submit tạo một job tuần tự cho tất cả điều kiện được chọn. Để chạy
cả ablation context, truyền `--conditions P0 P1 P2 P3 P0_comment P3_comment`.
Runner mặc định dùng val. Dùng `--split test` và thư mục khác sau khi khóa cấu
hình. `--model` chọn checkpoint Hugging Face khác hỗ trợ chat template.
Script dùng venv cũ và cache `/datastore/$USER/models/huggingface/hub` cho cả
model đã có lẫn file chưa cache. Revision được lưu và dùng lại khi resume.

## Theo dõi kết quả

```bash
squeue -u "$USER"
tail -f logs/baselines_JOBID.out
cat runs/first_baselines_val/results.csv
```

Thư mục run có một bảng chung `results.csv`, `metrics.json` theo từng nhãn,
`plan.json` và `backend.json` để truy vết, cùng `P*/predictions.jsonl` chứa raw
output, nhãn, trạng thái và số token. CSV cập nhật mỗi 25 mẫu và cuối mỗi điều
kiện. Bảng có EN/IT/NL, `language_mean` và `pooled`. Khi còn `provisional`, mẫu
chưa chạy và output lỗi vẫn nằm trong mẫu số. Dùng dòng `complete` khi so điểm.

Resume với đúng lệnh và thư mục run cũ. Runner kiểm tra hash, revision và môi
trường backend, rồi tiếp tục từ ID chưa ghi. Dùng thư mục mới khi đổi cấu hình.
