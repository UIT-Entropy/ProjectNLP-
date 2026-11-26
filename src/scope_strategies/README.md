# Đối chứng chiến lược ngôn ngữ cho scope

Before running commands, load the source path from the repository root: `. .\scripts\env.ps1` (PowerShell) or `source scripts/env.sh` (Bash). See the [module map](../README.md).

Một backbone chọn bằng điểm **validation đơn lẻ** của scope_v1, không dùng điểm test để chọn. Hiện là mDeBERTa. Một job GPU chạy bảy stage tuần tự:

1. multilingual: train EN+IT+NL từ pretrained, chọn best bằng mean-language dev Macro-F1.
2. mono_en/mono_it/mono_nl: mỗi model bắt đầu độc lập từ cùng pretrained, train và chọn best chỉ bằng train/dev ngôn ngữ đó.
3. adapt_en/adapt_it/adapt_nl: bắt đầu từ best multilingual của chính run mới, train tiếp từng ngôn ngữ với lr=5e-6, tối đa 3 epoch; chấm epoch 0 và có thể giữ model chưa thích nghi nếu dev không tăng.

Giữ nguyên stereotype=yes, split archive, seed=42, head scope, tokenizer/windowing và loss class-weighted theo train của stage. Không thêm external data hoặc hard pairs chưa được review. Threshold cố định .5 cho mọi stage. Monolingual và multilingual có cùng giới hạn epoch nhưng khác số update vì khác lượng train; adapted có thêm compute. Đây là so sánh chiến lược thực dụng, chưa phải ablation khớp tổng update budget.

Lưu raw predictions val/test, checkpoint, history, tokenization và metrics từng stage. Cuối run ghép ba monolingual và ba adapted để so với multilingual trên đúng 396 test mẫu. `comparison/REPORT.md` và metrics.json ghi cả ba chiến lược, cùng hệ thống chọn chiến lược từng ngôn ngữ **bằng validation**. Test đã được quan sát trong analysis, không gọi là final holdout mới.

Trong PowerShell máy cá nhân:

```powershell
E:
cd E:\qwen_graph_builder
ssh -i "$env:USERPROFILE\.ssh\id_ed25519" phuocnth@hpc.uit.edu.vn
```

Trong SSH Bash:

```bash
cd /datastore/$USER/projects/qwen_graph_builder
RUN_TAG=scope_lang_v1 bash scripts/submit_scope_strategies.sh
```

Nếu run đã được agent submit, **không nhập lệnh trên lần nữa**. Xem job đã có:

```bash
cd /datastore/$USER/projects/qwen_graph_builder
job_id=$(cat runs/scope_strategies/scope_lang_v1/job_id.txt)
job_id="${job_id%%;*}"
squeue -j "$job_id"
tail -f "logs/scope_languages_${job_id}.out"
sacct -j "$job_id" --format=JobID,State,ExitCode,Elapsed
```

Mọi output nằm ở runs/scope_strategies/scope_lang_v1/. Checkpoint resume theo epoch, model hoàn tất được xác minh hash rồi bỏ qua. Chỉ khi job trước đã kết thúc, resume cùng run bằng `RUN_TAG=scope_lang_v1 sbatch scripts/run_scope_strategies.sh`; xem log theo job ID mới. Manifest chặn thay đổi code/data/config và kiểm tra checkpoint cha trước khi adaptation.

Venv cũ và .scope_deps được dùng lại; cả model/tokenizer dùng HF_HUB_CACHE=/datastore/$USER/models/huggingface/hub. Cache thiếu tự tải đúng datastore. Không có scancel trong scripts.
