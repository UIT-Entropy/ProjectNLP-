# Teacher benchmark — Amazon Bedrock Sydney

Before running commands, load the source path from the repository root: `. .\scripts\env.ps1` (PowerShell) or `source scripts/env.sh` (Bash). See the [module map](../README.md).

**New offline prompts:** use `bedrock_bench.task_c_prompt --protocol v2` and the
[experiment protocol](../../docs/EXPERIMENT_PROTOCOL.md). This renders prompts only.
The API instructions below and `bedrock_bench.v2` are historical protocols; they
do not run the new generation/distillation experiment matrix.

**Phiên bản mới Direct/CoT:** xem [V2_GUIDE.md](V2_GUIDE.md), chạy `bedrock_bench.v2`. File này mô tả v1 Structured rationale đã dừng; không nhầm hai nhánh.

Ma trận đúng 7 dòng: Qwen7B LoRA Direct (chờ prediction bên ngoài), DeepSeek-V3.2 Direct/Structured rationale, Qwen3-235B-A22B-2507 Direct/Structured rationale, gpt-oss-120b Direct/Structured rationale. Không gọi Claude. Không train lại LoRA của bạn.

## Dữ liệu và cách so sánh

- Đúng 396 test EN/IT/NL trong `archive/`, lọc stereotype=yes như baseline.
- Gold không gửi vào API. Không retrieval/few-shot từ test. Giữ toàn bộ title, description và comment.
- Direct chỉ JSON scope/identities. Structured rationale thêm target_text, evidence và justification tối đa 3 câu; không yêu cầu internal CoT dài.
- Hai mode cùng maxTokens=4096 và temperature=0. Đây là so output mode, không tự tắt internal reasoning của model. Native reasoningContent nếu có nằm trong raw response, không trộn vào final JSON. Nếu model không ra final nhãn trước maxTokens, ghi incomplete và tính sai; không tăng budget âm thầm.
- Label metrics được tính độc lập với chất lượng evidence. Quote không khớp bị gắn grounding_valid=false nhưng không xóa nhãn hợp lệ.
- Format là prompt-only JSON với cùng chính sách cho cả ba model. Chỉ bỏ một Markdown fence ngoài cùng nếu có; không sửa scope, không thêm identity, không sửa JSON hỏng. Pilot native JSON Schema trên gpt-oss cho output lỗi prefix, nên không dùng native schema riêng cho một số model. Pilot kỹ thuật nằm ở `teacher_matrix_pilot_v0`/`teacher_matrix_pilot_native_schema_v0`, không gộp với kết quả benchmark chính.
- Missing/refused/invalid vẫn ở mẫu số. JSON phải khớp keys theo mode. Identity Macro-F1 báo cả fixed 9 lẫn gold-supported, Micro-F1 cũng lưu; bảng chính dùng fixed 9 và Exact Match scope+toàn bộ identity set.
- Không dùng TEST output làm dữ liệu distill. Sau này tạo teacher supervision riêng trên TRAIN.

## Credentials

Key local nằm trong `.env`, đã bị Git ignore. Code tự đọc `AWS_BEARER_TOKEN_BEDROCK` và `AWS_REGION`; không lưu key vào manifest, prediction hay log. Không upload `.env` lên HPC. Không cần GPU hoặc SSH để gọi Bedrock. Key đã chia sẻ trong chat nên nên rotate, cập nhật `.env` ở máy cá nhân bằng editor, không gửi lại key vào chat.

Region đã chọn: **ap-southeast-2 (Sydney)**. Dùng Bedrock Runtime Converse, bearer-token authentication; không dùng Anthropic key. Model IDs/rates nằm ở catalog.json, Standard/Sydney kiểm tra 19/10/2026. Model public availability không đảm bảo tài khoản có quyền/quota.

## Chạy local PowerShell

```powershell
E:
cd E:\qwen_graph_builder
python -B -m unittest bedrock_bench.test_bench

# Chỉ prepare khi chưa có run, offline, không tính phí:
python -B -m bedrock_bench.bench prepare --region ap-southeast-2

# Pilot 1 request, giữ budget tổng run 25 USD:
python -B -m bedrock_bench.bench run --max-usd 25 --max-requests 1

# Tiếp tục 6 cấu hình tuần tự, không cần Slurm:
python -B -m bedrock_bench.bench run --max-usd 25
```

Code đã prepare sẵn thì bỏ lệnh prepare. `--max-requests` là số request mới trong lần gọi lệnh, không phải mỗi model. `--max-usd` là tổng toàn benchmark run. Không tự retry request lỗi/timeout/uncertain, vì có thể đã bị tính phí; reservation vẫn giữ. Không chạy hai writer cùng run. Không fallback đổi model nếu access denied.

Muốn chỉ chạy một cấu hình:

```powershell
python -B -m bedrock_bench.bench run --max-usd 25 --experiment deepseek_v32_structured_rationale
```

## Output

```text
runs/bedrock_bench/teacher_matrix_v1/
  config.json / plan.json / prompts.json / inputs.json / manifest.json
  cost_estimate.json
  results.csv                         # đúng 7 dòng, cập nhật sau mỗi request
  RESULTS.md                          # bảng giống ảnh, chưa xong để dấu —
  experiments/<model>_<mode>/
    events.jsonl                      # request reservation, raw Converse output, usage
    predictions.json / predictions.csv
    metrics.json / results.csv
```

Chi phí dự toán dựa trên prompt thật, heuristic token, Direct 256 output/câu và Structured 3000 output/câu. Usage Converse thực tế lưu inputTokens/outputTokens; reasoning nếu nhà cung cấp tính trong output nằm trong usage đó. Không cộng lần nữa. Không phải mọi response đều dùng hết 4096 token.

Budget là dự phòng theo giá catalog, không phải hard cap trên tài khoản AWS hoặc số dư credit. Không giả định credit trả mọi loại chi phí. Dùng rate estimate, không tuyên bố đó là AWS invoice. Không bật prompt caching/tier priority. Region khác Sydney phải kiểm tra lại rate; code ghi rõ price proxy và tăng reservation dự phòng.

## Nhập prediction Qwen7B LoRA sau

CSV hoặc JSONL cần ba cột/keys: `id`, `gold`, `pred_target`, đủ chính xác 396 IDs. Invalid pred_target được tính sai. Gold phải khớp dataset để tránh nhập kết quả từ split khác. Khi bạn gửi prediction:

```powershell
python -B -m bedrock_bench.bench import-lora --predictions path/to/qwen7b_predictions.jsonl
```

Chỉ nhập prediction của model đã fine-tune, không lấy số 0,861 từ bảng để điền kết quả nếu chưa xác minh cùng split. Dòng này giữ WAITING_EXTERNAL khi chưa có file.

## Tài liệu nguồn

- https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-deepseek-deepseek-v3-2.html
- https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-qwen-qwen3-235b-a22b-2507.html
- https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-oss-120b.html
- https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html
- https://aws.amazon.com/bedrock/pricing/
