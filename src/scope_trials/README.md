# Scope optimization suite — một job GPU

Before running commands, load the source path from the repository root: `. .\scripts\env.ps1` (PowerShell) or `source scripts/env.sh` (Bash). See the [module map](../README.md).

Một wrapper gọi sbatch **đúng một lần**, không array, không submit job con. Job giữ một GPU MIG 2g.35gb và chạy các phép thử tuần tự. Không có scancel. Model mDeBERTa, train/dev/test archive EN/IT/NL stereotype=yes; không thêm external data hay các bản synthetic chưa duyệt.

## Trong job có gì?

1. Tensor smoke trên GPU: gradient SupCon, evidence masking và pair margin. Đây là sanity check, không chứng minh accuracy hay toàn bộ train loop đúng.
2. Audit inference tám cấu hình trên checkpoint multilingual cũ: BF16/FP32 × mixed-batch 4, NL-batch 4, NL-batch 1, NL-fixed-padding batch 4. Chỉ đọc checkpoint, không update weights.
3. Chấm lại bảy checkpoint scope_lang_v1 bằng FP32, batch 1, TF32 off. Nếu weights/config/tokenizer giống mà xác suất cùng input lệch quá 1e-5, lưu gate và dừng trước train mới. Cấu hình chuẩn được định trước, không chọn theo test score. Checkpoint cũ vẫn là checkpoint được chọn bằng validation BF16 trong run cũ.
4. Ba fold OOF trên TRAIN theo context. Train đúng hai epoch, chọn last epoch cố định; fold held-out không quyết định checkpoint/early stop. Không dùng dev/test thật cho OOF. Xuất prediction và review priority theo p_true; đây không phải implementation Cleanlab.
5. **19 lượt train chính**, tuần tự:
   - multilingual baseline;
   - 3 monolingual cùng update budget;
   - 3 multilingual giảm số mẫu để khớp cỡ train từng ngôn ngữ;
   - hard replay, supervised contrastive, replay+contrastive;
   - comment-only, description budget 192 thay vì 96;
   - 3 lượt multilingual→adapt ngôn ngữ, chấm cả epoch 0;
   - thêm seed 17/123 cho baseline và replay (seed mặc định 42).
6. Hai nhánh tùy chọn: reviewed pair-margin và reviewed token-evidence. Thiếu annotation tương ứng sẽ ghi **SKIPPED**, không tự tạo gold. Code đã có nhưng chưa được kiểm chứng end-to-end với annotation thật.

Ngân sách mặc định baseline/controls là 3 epoch×96 optimizer updates, microbatch 4, accumulation 4. Mỗi epoch lấy các permutation lặp đến đủ số update. Adaptation lr=5e-6, 2 epoch theo lượng data ngôn ngữ đó, có epoch-0 candidate. Train dùng AMP, validation/test FP32 batch 1. Context dài hơn giữ đủ comment bằng cửa sổ nhưng có thể đổi số cửa sổ — đây là ablation representation, không phải chứng minh tác dụng của riêng độ dài description.

Hard replay sử dụng **gold gốc của train**, không nhập file 60 cặp chưa review ở analysis. Candidate OOF có .15≤p_true<.65; các bất đồng cực mạnh không được ưu tiên lặp. Không xóa chúng khỏi train hay tự sửa nhãn. Mỗi window hard lặp thêm tối đa một lần, tổng phần thêm không quá 25% cửa sổ sau replay. Đây là heuristic thử nghiệm, không xác nhận candidate có gold sạch. CE class weighting vẫn tính từ train gốc. Contrastive dùng gold scope của các row trong batch; đây là supervised contrastive ablation, không phải tái lập CLINE.

Mọi lựa chọn model/nhánh dựa vào dev; test đã được quan sát trong research nên không phải final holdout mới. Các thử nghiệm cỡ dữ liệu và update budget vẫn khác độ đa dạng/ngôn ngữ; đọc cùng nhau để xem tác dụng, không coi một cột là giải thích nhân quả hoàn chỉnh.

## Chạy và theo dõi

Tại máy cá nhân PowerShell:

```powershell
E:
cd E:\qwen_graph_builder
ssh -i "$env:USERPROFILE\.ssh\id_ed25519" phuocnth@hpc.uit.edu.vn
```

Trong SSH Bash, nếu chưa có job được submit:

```bash
cd /datastore/$USER/projects/qwen_graph_builder
RUN_TAG=scope_trials_v1 bash scripts/submit_scope_trials.sh
```

Nếu agent đã submit, không chạy lại. Theo dõi:

```bash
cd /datastore/$USER/projects/qwen_graph_builder
job_id=$(cat runs/scope_trials/scope_trials_v1/job_id.txt)
job_id="${job_id%%;*}"
squeue -j "$job_id"
tail -f "logs/scope_trials_${job_id}.out"
sacct -j "$job_id" --format=JobID,State,ExitCode,Elapsed
```

Cache/venv cũ: /datastore/$USER/models/huggingface/hub và /datastore/$USER/venv. Dependencies mới không cần cài thêm. Run script giới hạn 4 giờ; thời gian thực tế chưa đo. Có checkpoint theo epoch và completed hashes để resume, không cần xếp nhiều job. Chỉ khi job trước đã kết thúc mới resume một job cùng run: `RUN_TAG=scope_trials_v1 sbatch scripts/run_scope_trials.sh`. Không sửa code/data/config giữa run; verifier từ chối thay đổi.

## Artifact

Trong runs/scope_trials/scope_trials_v1/:

- manifest/config và train/val/test.jsonl: input frozen.
- inference_audit*/: xác suất tám cấu hình và summary; audit_location.json ghi thư mục hiện dùng.
- reference_fp32/: chấm lại checkpoint cũ và invariance_gate.json.
- oof/: fold assignments, held-out train prediction, hard IDs và review queue.
- stages/: từng phép thử với best/, last.pt, history, tokenization, prediction val/test, metrics, provenance.
- experiment_status.json: completed/failed/SKIPPED. Phép thử độc lập lỗi được ghi và các phép khác tiếp tục; cuối job trả lỗi nếu có nhánh chính thất bại. Lỗi gate/OOF dừng sớm vì ảnh hưởng tính hợp lệ của phần còn lại.
- comparison/: bảng REPORT.md, metrics.json, các nhóm monolingual/adapted được ghép theo ngôn ngữ; mean/std qua seed baseline/replay. Không chọn seed tốt nhất để báo như phương pháp mới.

Evidence tùy chọn truyền REVIEWED_EVIDENCE khi submit, mỗi JSONL row gồm reviewed=true, source_split=train, row_index, window_index, input_ids_sha256, labels (0/1/-100, đúng số token). Token chưa annotate dùng -100. Pair tùy chọn truyền REVIEWED_PAIRS với reviewed=true, source_split=train, individual_id/group_id có nhãn đúng trong train gốc. Các file này được freeze bằng hash. Không cung cấp file thì nhánh được skip có lý do.

Kiểm tra CPU: `python -B -m unittest scope_trials.test_logic -v`. Không có GPU training trong test CPU. Các run cũ scope_v1/scope_lang_v1 và checkpoint gốc được giữ nguyên.
