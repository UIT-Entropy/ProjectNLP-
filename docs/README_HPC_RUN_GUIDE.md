# Chạy hai baseline trên GPU HPC — bản đã rà logic

Có 6 tác vụ: baseline và baseline_context, mỗi nhánh chạy EN / IT / NL. Dùng model **Qwen/Qwen2.5-14B-Instruct**, NF4 4-bit, GPU Slurm `normal`, `uit`, `2g.35gb:1`, 4 CPU, 48G RAM. Dependencies inference không đổi.

| Ngôn ngữ | Tổng test v8 | Chọn stereotype=yes | Context dùng chung |
|---|---:|---:|---:|
| EN | 159 | 107 | 20 |
| IT | 229 | 119 | 14 |
| NL | 274 | 170 | 18 |

Một baseline được chấm trên 396 comment, tách metrics theo ngôn ngữ. Chỉ chạy các test nội bộ này; không dùng train/val để inference. Bộ chạy kiểm tra SHA-256 của data, không chỉ nhìn tên file. EN 110/110 là bản cũ và sẽ bị chặn trước khi load model.

## 1. Dừng hoặc đợi run cũ trước khi cập nhật code

Nếu đang có phiên SSH, kiểm tra:

```bash
squeue -u "$USER"
```

Đợi run cũ kết thúc, hoặc hủy đúng job ID cũ bằng `scancel` nếu bạn muốn dừng nó. Đợi các tác vụ CG biến mất trước khi chạy bộ mới. Lần cập nhật này thay đổi prompt/config/resume; dùng RUN_TAG mới `review_v2`, không chép kết quả clean_run/clean_v8 vào đó.

## 2. Máy cá nhân: mở PowerShell và đồng bộ

**Các lệnh dưới đây chạy trên Windows**, không phải trong SSH:

```powershell
cd "E:\qwen_graph_builder"
Get-Location
Get-ChildItem src, prompts, scripts, archive
scp -i "$env:USERPROFILE\.ssh\id_ed25519" -r src prompts scripts docs README.md requirements.txt phuocnth@hpc.uit.edu.vn:/datastore/phuocnth/projects/qwen_graph_builder/
scp -i "$env:USERPROFILE\.ssh\id_ed25519" -r archive phuocnth@hpc.uit.edu.vn:/datastore/phuocnth/projects/qwen_graph_builder/
```

Đợi cả hai lệnh scp hoàn tất thành công. Cần chép cả code lẫn archive; chỉ chép code sẽ vẫn giữ TSV cũ trên HPC. Không chạy lại script chia dataset, không tạo lại venv, không cài lại requirements khi dependencies không đổi.

Sau đó SSH:

```powershell
ssh -i "$env:USERPROFILE\.ssh\id_ed25519" phuocnth@hpc.uit.edu.vn
```

Nhập passphrase của SSH key nếu được hỏi. Khi thấy `phuocnth@login01:...$`, các bước tiếp theo chạy trong phiên SSH này.

## 3. HPC: kiểm tra data trước khi dùng GPU

```bash
cd /datastore/$USER/projects/qwen_graph_builder
source scripts/env.sh
source /datastore/$USER/venv/bin/activate
export HF_HOME="/datastore/$USER/models/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
export MODEL_ID="Qwen/Qwen2.5-14B-Instruct"
unset SMOKE_LIMIT DATA_ARCHIVE GRAPH_MAX_NEW_TOKENS REASON_MAX_NEW_TOKENS SMOKE_FIRST CONTEXT_FAILURE_POLICY
mkdir -p logs
which python
python -m baseline.preflight --data archive
```

Đây là kiểm tra file/hash/schema/số mẫu nhỏ phục vụ chuẩn bị, không load model hay chạy inference trên login node. Phải thấy EN `159/107`, IT `229/119`, NL `274/170` và `[preflight] PASS`. Nếu báo hash/data khác v8, sửa bước scp trước; không submit bỏ qua lỗi.

Cache tokenizer/model luôn ở `/datastore/$USER/models/huggingface/hub`; file đã có dùng lại, file thiếu tải vào đó trên compute node. Không dùng model 4B. Máy compute vẫn cần mạng nếu cache thiếu.

## 4. Một lệnh submit cho cả 6 tác vụ

**Trong SSH, tại thư mục gốc project**:

```bash
RUN_TAG=review_v2 bash scripts/submit_baselines.sh
```

Chỉ cần lệnh này; wrapper gọi sbatch và chạy các bước cho bạn. Các script Slurm chạy từng bước đã được dọn khỏi code hiện tại. Wrapper sẽ:

1. Kiểm tra data v8 và ghi manifest code/data/config.
2. Submit một job array 0–5, tối đa một tác vụ chạy cùng lúc.
3. In `[submitted] RUN_TAG=review_v2 JOB_ID=...` và lưu ID vào `runs/review_v2/job_id.txt`.
4. Chặn lần dán lệnh thứ hai với cùng RUN_TAG. Nếu đã có marker nhưng chưa thấy ID, kiểm tra queue; đừng đổi tag và submit liên tiếp khi chưa rõ lần trước đã được nhận hay chưa.

Mỗi tác vụ có tối đa 4 giờ. Có thể thay thời gian trong chính lệnh submit, ví dụ:

```bash
RUN_TAG=review_v2 bash scripts/submit_baselines.sh --time=08:00:00
```

Chọn một trong hai lệnh, không chạy cả hai. Time limit áp dụng cho từng tác vụ và phải nằm trong giới hạn HPC. Slurm resources/queue/mạng và driver vẫn phải được kiểm tra trên HPC; local không chứng minh được các yếu tố đó.

## 5. Tác vụ tự kiểm tra rồi chạy đầy đủ

| Index | Pipeline | Ngôn ngữ |
|---:|---|---|
| 0 | baseline: graph triples từ title+description+comment | EN |
| 1 | baseline | IT |
| 2 | baseline | NL |
| 3 | baseline_context: title+description graph + raw comment | EN |
| 4 | baseline_context | IT |
| 5 | baseline_context | NL |

Trước inference, compute node kiểm tra GPU libraries và manifest. Code/data/config đổi trong lúc chờ queue sẽ bị chặn. Mỗi tác vụ load một model lên GPU, dùng lại cùng instance cho các bước; không tự offload weights sang CPU/disk.

Run mới tự làm smoke kỹ thuật trên 2 mẫu/2 context trong `_smoke/`, kiểm tra có ít nhất một graph và một prediction schema-valid. Không dùng độ đúng gold làm tiêu chí smoke. Nếu toàn bộ smoke không hợp lệ thì dừng trước lượt đầy đủ và giữ lỗi/attempts để đọc. Smoke không chứng minh chất lượng nhãn hoặc bảo đảm mọi mẫu đều thành công.

Sau đó chạy toàn bộ graph → prediction → metrics. Cả hai pipeline cùng budget graph 4096, reasoning 512, sampling temperature 0.7/top-p 0.8/top-k 20, seed 42 với seed riêng theo sample/attempt để resume không đổi RNG của sample khác. Budget 4096 là trần, không bắt model sinh đủ số đó. Trạng thái từng stage được in ngay nhờ unbuffered logs.

Mặc định context failure policy là **error**: graph không dùng được thì lưu failed và tính sai, không thay bằng raw context trong điểm chính. Nếu cần một run có fallback riêng, chọn tag mới và đặt `CONTEXT_FAILURE_POLICY=raw` trước lệnh wrapper; metrics ghi riêng số fallback.

## 6. Xem queue và logs — không phải submit lại

```bash
job_id=$(cat runs/review_v2/job_id.txt)
job_id="${job_id%%;*}"
squeue -j "$job_id"
sacct -j "$job_id" --format=JobID,State,ExitCode,Elapsed
tail -f "logs/baselines_${job_id}_0.out"
```

Tiến độ token/shard hoặc warnings có thể ở stderr:

```bash
tail -f "logs/baselines_${job_id}_0.err"
```

Đổi `_0` thành `_1`…`_5` để xem tác vụ khác. File log chỉ xuất hiện khi tác vụ bắt đầu trên compute node; PD là đang chờ. `[stage] START`, `[model] Loaded`, `[model] Reusing`, `[smoke]`, `[stage] END` cho biết đang ở đâu. GPU log trước khi load có thể ghi “No running processes found”; kiểm tra stage tiếp theo để biết model đã load chưa.

Ctrl+C khi tail chỉ thoát xem log. Exit SSH hoặc tắt máy cá nhân không dừng job; file vẫn nằm trong datastore. Nếu terminal im lặng bất thường, Ctrl+Q rồi kiểm tra queue; wrapper sẽ chặn việc submit lặp cùng tag.

## 7. Outputs và kiểm tra kết thúc

Ví dụ EN:

```text
baseline/outputs/en/review_v2/
  _smoke/
  graphs_en_test_v8.jsonl
  predictions_en_test_v8.jsonl
  predictions_en_test_v8_evaluation/metrics.json
  predictions_en_test_v8_evaluation/cases.csv

baseline_context/outputs/en/review_v2/
  _smoke/
  context_graphs_en_test_v8.jsonl
  predictions_en_test_v8.jsonl
  predictions_en_test_v8_evaluation/metrics.json
  predictions_en_test_v8_evaluation/cases.csv
```

IT/NL tương tự. Job kết thúc thành công có thể vẫn có mẫu graph/classification lỗi: xem n_selected, n_graph_ok, n_prediction_ok, n_raw_fallback và cases.csv. Mẫu số full test phải là 107/119/170; không bỏ mẫu lỗi để nâng điểm. Graph và prediction được flush theo record. File bị đứt ở lần ghi cuối có thể được backup và phục hồi khi resume; JSON lỗi giữa file bị từ chối.

## 8. Resume một tác vụ đã bị dừng

Kiểm tra job cũ của tác vụ đó đã dừng, giữ code/data/config như manifest. Ví dụ chạy lại index 4 trong cùng prepared run:

```bash
RUN_TAG=review_v2 sbatch --array=4 scripts/run_baselines.sh
```

Đây là lệnh resume chủ động, không phải bước bổ sung sau lần submit đầu. Kernel lock ngăn hai tác vụ cùng ghi một output. Khi prediction đã bắt đầu, pipeline giữ nguyên graph artifact của nó, resume prediction chưa ok; không tự sửa graph giữa chừng. Nếu muốn thay prompt/model/budget hoặc dựng lại graph, đồng bộ code khi không có job cũ đang chạy và tạo RUN_TAG mới bằng wrapper.

Để debug từng bước, có thể gọi Python module tương ứng với arguments tường minh; đường chạy khuyến nghị cho thí nghiệm vẫn là submit_baselines.sh. Đọc [review logic và giới hạn](REVIEW_BASELINES.md), [baseline](../src/baseline/README.md), [context baseline](../src/baseline_context/README.md) và [quy định HPC](README_HPC_UIT_CODEX.md).
