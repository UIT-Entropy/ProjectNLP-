# Scope fixes: thí nghiệm tiếp theo

Before running commands, load the source path from the repository root: `. .\scripts\env.ps1` (PowerShell) or `source scripts/env.sh` (Bash). See the [module map](../README.md).

Đọc [hướng dẫn metric và chú thích mọi phương pháp](RESULTS_GUIDE.md) để hiểu các cột trong `results.csv`, pooled/mean-language F1, accuracy, các baseline và thí nghiệm mới.

Độc lập với `scope_trials/` đã chạy. Không sửa dữ liệu hoặc checkpoint cũ.

## Câu hỏi và cấu hình

Mỗi cấu hình dùng seed 42, 17, 123, bắt đầu từ pretrained mDeBERTa cùng revision:

| Family | Epoch tối đa | Patience | Class-weight power | Mục đích |
|---|---:|---:|---:|---|
| control_3ep | 3 | 3 | 1 | Đối chứng lịch cũ |
| long_8ep | 8 | 3 | 1 | Kiểm tra dừng học quá sớm |
| long_sqrt_weights | 8 | 3 | 0,5 | Giảm mức bù mất cân bằng |
| long_unweighted | 8 | 3 | 0 | CE không class weight |

Tổng 12 fits, tuần tự trong **một job**, không array. 96 optimizer updates/epoch; các lịch LR có tổng bước khác nhau nên đây là so sánh ngân sách/lịch học, không chỉ tác động số epoch. Không so loss tuyệt đối giữa các weight policy để suy ra ai tốt hơn.

Trước train, đánh giá lại ba backbone ensemble cũ trong `runs/scope_ensemble/scope_v1` bằng FP32 batch1. Sau train, thử bốn ensemble: ba backbone cũ trọng số đều; ba backbone cũ tối ưu trọng số/threshold bằng val; tất cả ứng viên trọng số đều; greedy thêm thành viên chỉ khi tăng val mean-language F1 (tối đa 5 thành viên, threshold 0,5). Mọi chính sách được lưu trước khi chấm ensemble trên test. Không dùng test error overlap để chọn thành viên; bảng overlap dùng validation. Đây là tìm kiếm exploratory trên val nhỏ, không bảo đảm tăng điểm. Chưa chạy distillation.

Kết quả bổ sung: `reference_fp32/<backbone>/`, `ensembles/<policy>/`, `ensemble_selection.json`, `validation_error_overlap.json`; cả prediction và metric được giữ. `results.csv` của run chứa train experiments, FP32 reference và ensemble.

Hai nhánh `reviewed_pair_seed_42` và `reviewed_evidence_seed_42` chỉ chạy khi có annotation TRAIN đã review; nếu chưa có ghi `SKIPPED`. Schema giữ như `src/scope_trials/README.md`. Không tự gán rationale hoặc tự sửa gold. Những nhánh này chưa phải một kiến trúc grounding mới.

Train F1 được tính mỗi epoch cùng validation; inference FP32 batch1, TF32 off. Train metrics dùng các sample model đã học nên chỉ để chẩn đoán. Best checkpoint và ứng viên cuối chỉ chọn bằng validation mean-language F1; test dùng báo cáo. Test hiện tại đã được quan sát qua các vòng phát triển, nên kết quả vẫn mang tính exploratory.

## Thư mục và CSV

```text
scope_fixes/                        # code, tests, registry
runs/scope_fixes/<RUN_TAG>/
  plan.json                        # cấu hình cố định trước train
  manifest.json                    # SHA256 code/data/config/annotation
  experiment_status.json
  results.csv                      # mọi cấu hình của run: PENDING/RUNNING/COMPLETED/FAILED/SKIPPED
  selection.json                   # winner chọn bằng validation
  experiments/<family>_seed_<seed>/
    config.json
    train.jsonl / val.jsonl / test.jsonl
    inputs.json                    # kiểm tra input khi resume
    deberta/
      history.json                 # train loss, train F1, validation mỗi epoch
      loss_policy.json
      best/ / last.pt / completed.json
      val_predictions.jsonl / test_predictions.jsonl / metrics.json
results.csv                        # registry chung các run scope có artifact trên máy hiện tại
```

CSV lưu metric dạng 0–1; có pooled F1, accuracy, F1 EN/IT/NL, F1 từng nhãn, confusion counts, seed, best epoch, trạng thái và đường dẫn. Cập nhật atomically sau mỗi trạng thái. CSV local và HPC phản ánh artifact có trên từng máy, không tự đồng bộ. Các báo cáo graph cũ dùng schema khác không được trộn vào registry scope. OOF không được tính là test.

## Chạy trên HPC

PowerShell máy cá nhân:

```powershell
E:
cd E:\qwen_graph_builder
ssh -i "$env:USERPROFILE\.ssh\id_ed25519" phuocnth@hpc.uit.edu.vn
```

Sau khi code được đồng bộ lên HPC, chạy trong SSH:

```bash
cd /datastore/$USER/projects/qwen_graph_builder
RUN_TAG=scope_fixes_v1 bash scripts/submit_scope_fixes.sh
```

Wrapper activate venv cũ và gọi đúng một lần `sbatch`. Không submit lại khi đã có job id. Model dùng cache `/datastore/$USER/models/huggingface/hub`; file thiếu tải vào chính cache này. Không cài lại venv. Không chạy train trên login node.

```bash
squeue -u "$USER"
# Thay JOBID bằng id wrapper trả về:
tail -f logs/scope_fixes_JOBID.out
cat runs/scope_fixes/scope_fixes_v1/results.csv
```

Nếu job kết thúc do time limit, checkpoint resume theo epoch. Kiểm tra job cũ đã kết thúc rồi mới submit một job tiếp tục:

```bash
RUN_TAG=scope_fixes_v1 sbatch --export=ALL scripts/run_scope_fixes.sh
```

Không dùng lệnh resume khi job còn pending/running. Run có file lock ngăn hai writer nhưng không tự hủy job submit dư.

Tạo lại registry local từ artifact đã tải:

```powershell
python -B -m scope_fixes.suite registry
python -B -m unittest scope_fixes.test_suite scope_trials.test_logic
```
