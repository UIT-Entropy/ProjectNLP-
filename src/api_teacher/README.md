# API teacher baseline — Claude / OpenAI, Qwen7B LoRA sau

Before running commands, load the source path from the repository root: `. .\scripts\env.ps1` (PowerShell) or `source scripts/env.sh` (Bash). See the [module map](../README.md).

Mặc định hiện tại: **Claude Sonnet 4.6 qua Anthropic Messages API**. Vẫn hỗ trợ OpenAI khi chỉ định model tương ứng. Chưa train/distill student. Không cần GPU/HPC. Dùng test nội bộ `archive/`, EN/IT/NL, lọc `stereotype=yes`: **396 câu (107/119/170)** như baseline. Có thể chọn `--split val` để so teacher trên validation trước; dữ liệu test đã quan sát qua nhiều vòng nên kết quả là exploratory.

## Chạy Claude với credit thử nghiệm

Run Claude đã được prepare offline, chưa gọi API trả phí. Claude dùng HTTPS từ Python standard library, không cần cài SDK Anthropic hay dependencies GPU.

```powershell
E:
cd E:\qwen_graph_builder

$apiSecret = Read-Host "ANTHROPIC_API_KEY" -AsSecureString
$env:ANTHROPIC_API_KEY = [System.Net.NetworkCredential]::new('', $apiSecret).Password

# Pilot 5 câu, cap tổng run 4,50 USD:
python -B -m api_teacher.cli run --max-usd 4.50 --max-requests 5

# Tiếp tục cùng run; không gọi lại ID đã attempted:
python -B -m api_teacher.cli run --max-usd 4.50

Remove-Item Env:ANTHROPIC_API_KEY
```

Default run: `runs/api_teacher/claude_sonnet46_test_v1/`. Cap 4,50 USD là giới hạn budget tính theo ledger của run, không phải toàn tài khoản; cần trừ usage ở nơi khác và kiểm tra số dư thực. Credit người mới không được mặc định luôn là 5 USD. Nếu giá/token thực tế khác dự toán, code có thể dừng trước khi hết 396 câu. Đừng tăng cap chỉ vì muốn chạy đủ khi chưa kiểm tra balance.

Prompt, 396 input và metric giữ nguyên so với pipeline trước. Claude dùng `output_config.format` JSON Schema và `thinking.type=disabled`; không gửi tham số OpenAI `store` hay `reasoning`. Thinking tắt không làm model hoàn toàn deterministic. Usage/cache read/cache write được tính theo định dạng Anthropic, không dùng công thức input-token của OpenAI.

Giá Standard Claude kiểm tra 18/10/2026: Sonnet 4.6 input $3/output $15 mỗi triệu token, Haiku 4.5 input $1/output $5. Với proxy input hiện tại và 256 output token/câu, ước tính khoảng **$3,09 Sonnet** / **$1,03 Haiku**; không phải báo giá hay token count chính xác. Script dùng heuristic character/3 cho Claude, không dùng tokenizer OpenAI như tokenizer Claude.

Thử Haiku ở run riêng, không tự fallback giữa chừng:

```powershell
python -B -m api_teacher.cli prepare --model claude-haiku-4-5-20251001 --run runs/api_teacher/claude_haiku45_test_v1
python -B -m api_teacher.cli run --run runs/api_teacher/claude_haiku45_test_v1 --max-usd 2
```

Nguồn chính thức:

- https://platform.claude.com/docs/en/about-claude/pricing
- https://platform.claude.com/docs/en/build-with-claude/structured-outputs
- https://platform.claude.com/docs/en/models/haiku-4-5/overview

Các run prepare trước khi đổi code sẽ không qua hash verification; dùng run mới. Không re-prepare hoặc ghi đè run đã có API events. Bản draft OpenAI local chưa có request được giữ trong `logs/`.

Đọc nguyên title/description/comment, không graph, không retrieval, không ví dụ lấy từ TEST. Prompt có định nghĩa scope và chín identity theo `src/baseline/labels.py`. Gold và prediction cũ không gửi vào API. Đây là định nghĩa dự án đang dùng, không tuyên bố đã xác minh mọi ca mixed scope với guideline chính thức.

Teacher trả `scope`, `identities`, `target_text`, evidence trích nguyên văn kèm source và một câu justification ngắn. Không yêu cầu CoT dài hoặc confidence tự khai. Structured Outputs dùng JSON Schema; code kiểm tra thêm taxonomy, identity trùng và evidence phải xuất hiện nguyên văn. Refusal/incomplete/invalid vẫn giữ trong mẫu số khi chấm điểm.

## Chi phí

Giá USD/1 triệu token, kiểm tra **18/10/2026**, Standard API:

| Model | Input | Output | Vai trò thử nghiệm |
|---|---:|---:|---|
| GPT-5.4 mini | 0,75 | 4,50 | Mốc chi phí thấp |
| GPT-5.4 | 2,50 | 15,00 | Teacher ứng viên |
| GPT-5.5 | 5,00 | 30,00 | Teacher ứng viên ngân sách cao hơn |

Đây không phải xếp hạng chất lượng trên StereoQueerEval. Hai model 5.4 pin snapshot; 5.5 là alias, response ghi model thực tế mà API trả. Quyền truy cập tùy tài khoản. `reasoning.effort=none`, output tối đa 512 token. Nếu thay chế độ reasoning phải tạo thí nghiệm riêng, tính lại ngân sách.

Nguồn giá và API:

- https://developers.openai.com/api/docs/models/gpt-5.4-mini
- https://developers.openai.com/api/docs/models/gpt-5.4
- https://developers.openai.com/api/docs/models/gpt-5.5
- https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=responses

`cost_estimate_test.json` chứa ước tính dựa trên chính prompt/schema và 396 input. Khi chưa cài tiktoken dùng heuristic character/3; nếu có tiktoken dùng o200k_base như proxy, không phải token count authoritative của server. Ước tính trung tâm giả định 256 output token/câu, không tính giảm giá cache. Cột conservative reservation dùng byte-length + framing reserve và max output; là dự phòng, không bảo đảm hóa đơn tuyệt đối. Usage thực tế được tính sau mỗi response, kể cả response không cho prediction hợp lệ.

## Model open-source/open-weight để đối chiếu

| Model | Vai trò | Chi phí |
|---|---|---|
| Qwen/Qwen2.5-7B-Instruct | Student LoRA dự kiến, đối chứng cùng backbone với bảng trước | Self-host: không có phí OpenAI/token; vẫn tốn GPU, lưu trữ và thời gian |
| Qwen/Qwen3-8B | Đối chứng backbone khác, cần giữ inference/thinking policy rõ ràng | Tùy chạy local hay thuê API |
| google/gemma-3-12b-it | Đối chứng open-weight khác họ; có điều khoản license riêng | Tùy hạ tầng/provider; không suy ra giá từ OpenAI |

Model cards chính chủ:

- https://huggingface.co/Qwen/Qwen2.5-7B-Instruct
- https://huggingface.co/Qwen/Qwen3-8B
- https://huggingface.co/google/gemma-3-12b-it

Chưa tích hợp API provider của model open-weight; script hỗ trợ OpenAI Responses API và Anthropic Messages API. Chưa tải model mới lên HPC.

## OpenAI tùy chọn — chạy ở PowerShell

```powershell
E:
cd E:\qwen_graph_builder
# Chỉ cài nếu môi trường chạy API chưa có các package này:
python -m pip install -r src/api_teacher/requirements.txt

# Offline, không cần API key, không phát sinh phí:
python -B -m api_teacher.cli estimate
```

Để thử mini, prepare một run mới rồi nhập key ở máy cá nhân bằng prompt ẩn (không gửi key vào chat):

```powershell
$apiSecret = Read-Host "OPENAI_API_KEY" -AsSecureString
$env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new('', $apiSecret).Password

python -B -m api_teacher.cli prepare --model gpt-5.4-mini-2026-03-17 --run runs/api_teacher/gpt54mini_test_v1

# Pilot 5 câu kiểm tra kết nối/schema; chưa phải metric đại diện:
python -B -m api_teacher.cli run --run runs/api_teacher/gpt54mini_test_v1 --max-usd 3 --max-requests 5

# Tiếp tục cùng run, không gọi lại ID đã attempted; cap là tổng toàn run:
python -B -m api_teacher.cli run --run runs/api_teacher/gpt54mini_test_v1 --max-usd 3

Remove-Item Env:OPENAI_API_KEY
```

Muốn thử GPT-5.4 ở thư mục riêng:

```powershell
python -B -m api_teacher.cli prepare --model gpt-5.4-2026-03-05 --run runs/api_teacher/gpt54_test_v1
python -B -m api_teacher.cli run --run runs/api_teacher/gpt54_test_v1 --max-usd 9
```

Tương tự GPT-5.5: `--model gpt-5.5`, run `gpt55_test_v1`, dự phòng cap 17 USD. Các cap là gợi ý dự phòng theo estimate hiện tại, không phải giá cố định; code dừng trước request nếu ngân sách dự phòng không đủ. Giá trong catalog có thể thay đổi, kiểm tra trước mỗi đợt.

Không dùng UI subscription ChatGPT như API credential. Script cần key và billing API riêng. Không in hoặc lưu key; không truyền qua CLI. OpenAI gửi `store=false`; Claude không có tham số này trong request hiện tại. Requests vẫn được gửi tới nhà cung cấp và chịu chính sách lưu trữ của nhà cung cấp.

## File kết quả và resume

```text
runs/api_teacher/<experiment>/
  manifest.json              # hash code/prompt/schema/config/dataset
  config.json / inputs.json / prompt.json
  cost_estimate.json
  events.jsonl               # start reserve, raw response, usage/error
  predictions.json           # labels + target/evidence/justification
  predictions.csv
  metrics.json               # pooled và per-language
  results.csv                # một dòng kết quả run
```

Metric: Identity Macro-F1 **fixed 9** và **gold-supported**, Identity Micro-F1, Scope Macro-F1, Exact Match (đúng scope và toàn bộ identity set). Báo cả hai biến thể macro để không nhầm cách tính với bảng của bạn. Ô metric của run chưa xong chứa missing predictions tính sai; luôn xem coverage/status. `COMPLETED_WITH_ERRORS` nghĩa đã attempted hết nhưng có output không hợp lệ.

Ledger lưu reserve trước request và usage sau response. SDK retry tự động bị tắt. Request timeout/crash sau khi gửi có thể đã bị tính tiền; ID đó không tự gọi lại khi resume, và reserve vẫn tính vào budget. Cần kiểm tra ledger trước khi quyết định chạy lại các ID lỗi; không tạo run mới cho toàn tập chỉ để retry vài câu. File bị ghi dở cần kiểm tra thủ công, script không âm thầm bỏ dòng ledger hỏng. Một writer/run nhờ OS file lock.

Chấm lại offline và test không gọi mạng:

```powershell
python -B -m api_teacher.cli evaluate --run runs/api_teacher/claude_sonnet46_test_v1
python -B -m unittest api_teacher.test_api
```

Prediction trên TEST chỉ dùng đánh giá. Dữ liệu distill Qwen7B sau này phải được teacher tạo riêng trên TRAIN; không trộn 396 output TEST vào student training.
