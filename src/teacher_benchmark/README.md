# Benchmark chung StereoQueerEval

Before running commands, load the source path from the repository root: `. .\scripts\env.ps1` (PowerShell) or `source scripts/env.sh` (Bash). See the [module map](../README.md).

**Chỉ cần xem [BENCHMARK.md](../../BENCHMARK.md).** Các run API teacher cũ khác prompt đã được dọn. Không có worker đang chạy và không tự gọi API.

Nguồn prompt duy nhất: `prompts/teacher/unified_v2.txt`, phiên bản `unified_v2_identity`. Direct và CoT cùng định nghĩa nhãn chi tiết, chỉ khác OUTPUT. Đây là zero-shot: không có mẫu dữ liệu kèm đáp án; ví dụ JSON chỉ minh họa cách viết mã.

- Test: 396 mẫu stereotype=yes, hate-only, EN/IT/NL.
- DeepSeek-V3.2, Qwen3-235B-A22B-2507, gpt-oss-120b × Direct/CoT.
- Temperature 0, max output 4096, Sydney/Standard, cùng parser và metrics.
- Qwen7B LoRA chờ import prediction từ bạn, không train/thay model.
- Dữ liệu duy nhất: `runs/teacher_benchmark/unified_test_v1/`.
- `results.csv` và raw output là artifact nội bộ; báo cáo người dùng là BENCHMARK.md ở root, tự cập nhật sau từng response/report.
- Identity đa nhãn, chuẩn hóa theo `l, g, b, t, q, i, a, nb, lgbtqia+`. `lg`, `gl`, `["lg"]` và `["l","g"]` tương đương; output ưu tiên array mã riêng. Parser gộp mã trùng, từ chối mã lạ, giữ nguyên raw response. `nb` và `lgbtqia+` là mã nguyên khối. Chấm theo tập nhãn, không phạt thứ tự.

Prompt đã đổi nên bảng hiện tại bắt đầu mới, chưa gọi API. Prediction và ledger chi phí của prompt trước được giữ nội bộ tại `logs/teacher_prompt_before_identity_v2/`, không trộn vào benchmark hiện tại. Chi phí trong bảng chỉ thuộc run mới, không phải tổng chi phí tài khoản AWS. Worker vẫn dừng.

PowerShell:

```powershell
E:
cd E:\qwen_graph_builder
python -B -m teacher_benchmark.run report
```

Khi được yêu cầu chạy tiếp, dùng một lệnh chung; không chạy hai writer cùng lúc:

```powershell
python -B -m teacher_benchmark.run run --max-usd 25
```

Lệnh run gọi API và tiêu credit, cần giữ máy bật/có mạng. Budget là cap ước tính của run, không phải hard cap AWS. `.env` giữ key local và bị Git ignore; không upload hoặc in key. Không gọi Claude.

Chấm Scope Macro-F1, Identity Macro-F1 fixed 9 và gold-supported, Identity Micro-F1, Exact Match. Invalid/refusal được giữ trong mẫu số. Chỉ hiển thị metric cuối khi đủ mẫu; `progress_*` tính trên phần đã attempted. Test đã được quan sát trong phát triển, nên kết quả là exploratory. Không đưa test output vào train/distill.

Test offline:

```powershell
python -B -m unittest teacher_benchmark.test_protocol bedrock_bench.test_v2
```
