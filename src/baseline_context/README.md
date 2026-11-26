# Baseline: video context graph + original comment

Before running commands, load the source path from the repository root: `. .\scripts\env.ps1` (PowerShell) or `source scripts/env.sh` (Bash). See the [module map](../README.md).

Nhánh này dựng **một graph từ title + description**, giữ comment nguyên văn để dự đoán target. Graph không chứa comment, comment object, liên kết đến comment entity hay gold label. Chưa có retrieval hoặc các biến thể raw/flat/graph_text/graph.

```text
TITLE + DESCRIPTION ── Qwen 14B ── objects–facts–participants graph
                                             │
COMMENT nguyên văn ──────────────────────────┤
                                             ↓ Qwen 14B
                                    predicted target
```

## Data và chia sẻ graph

Đọc test v8 của EN/IT/NL trong `archive/`, chọn bằng `--language en|it|nl`, lọc `stereotype=yes`: **EN 107 comment / 20 context; IT 119 / 14; NL 170 / 18**. `video_key` là SHA-256 của đúng hai chuỗi nguồn; không đưa sample ID, comment hoặc nhãn vào key. Đây là key theo nội dung context, không khẳng định có video ID thật trong dataset. Context trùng chính xác dùng chung graph; chuỗi khác nhau dù chỉ một ký tự tạo key khác nhau. Không chuẩn hóa source trước khi tính offsets.

## Biểu diễn

Graph bipartite gồm object nodes, proposition/fact nodes và incidence links biểu diễn bằng `participants`. Một fact có thể không có participant; không ép nối các thành phần rời nhau. Mỗi object có mentions với `source,span,start,end`; mỗi fact có proposition, exact evidence span, offsets, participants, attribution và polarity. Source chỉ có `title` hoặc `description`.

Ví dụ hợp lệ khi description là `Alice is lesbian.`:

```json
{
  "objects": [{"id":"V_O1","text":"Alice","kind":"PERSON",
    "mentions":[{"source":"description","span":"Alice","start":0,"end":5}]}],
  "facts": [{"id":"V_F1","proposition":"Alice is lesbian.",
    "source":"description","evidence_span":"Alice is lesbian.",
    "evidence_start":0,"evidence_end":17,
    "participants":[{"object_id":"V_O1","role":"referent"}],
    "attribution":"stated by the description","polarity":"affirmed"}],
  "alias_edges": []
}
```

Prompt yêu cầu giữ phủ định, lời trích dẫn, người phát biểu, tính bất định và phân biệt claim với sự thật. Định danh chỉ được dùng chung khi rõ ràng; không dùng tương đồng chủ đề hoặc phép ẩn dụ làm alias. Alias edges riêng là tùy chọn trong specification; V1 để chúng rỗng và dùng shared object cho đồng tham chiếu rõ ràng.

Python kiểm tra schema, unique IDs, references và `source_text[start:end] == span`. Nếu offsets sai nhưng span xuất hiện duy nhất, Python sửa và ghi diagnostics; nếu span lặp/mơ hồ thì yêu cầu sửa, không chọn vị trí tùy ý. Chỉ bỏ fact trùng chính xác về toàn bộ nội dung và provenance, không tự suy đoán hai proposition tương đương. JSON/span không hợp lệ có tối đa một retry. Graph rỗng trên input có nội dung được báo lỗi; không âm thầm xóa fact sai rồi nhận graph còn lại là thành công.

Kiểm tra substring không chứng minh semantic entailment. Cần audit người đọc trước khi kết luận độ chính xác của graph. Không dùng gold test để sửa graph. Mọi attempt, lỗi và sửa offsets được lưu.

## Reasoning

Classifier nhận **toàn bộ graph + nguyên văn comment**, không chọn top-K và không dựng comment graph. Identity hoặc participant trong context không tự động là target của comment. Prompt giữ định nghĩa scope và identity codes như baseline trước, nhấn mạnh người bị công kích khác speaker/ally/người chỉ được nhắc đến. Tập này hate-only nên không cho `none`.

Đầu ra: `target`, `evidence_fact_ids`, `explanation`. Evidence ID chỉ được trỏ đến fact thực trong context; danh sách rỗng hợp lệ nếu căn cứ nằm ở comment hoặc raw fallback. Gold được ghép sau khi chuẩn bị đầu vào và inference; không xuất hiện trong prompt.

Nếu context graph failed/missing/không hợp lệ, mặc định `--failure-policy error`: lưu failed và tính sai trên full subset. Tùy chọn `--failure-policy raw` dùng lại title + description nguyên văn với `context_mode=raw_fallback`, `context_error` và `context_graph_status`; evaluation đếm riêng số fallback. Không trình bày điểm run có fallback như điểm thuần graph mà bỏ qua cờ này.

## Cấu hình, artifact và giới hạn

Cả hai bước dùng `Qwen/Qwen2.5-14B-Instruct`, NF4 4-bit, seed 42, tối đa một retry. Bộ chạy mới dùng output budget graph 4096/reasoning 512 như nhánh baseline; standalone graph CLI vẫn default 2048. Seed gắn với sample/video key và attempt. Dùng chung `src/baseline/runtime.py` để loading/cache và dùng lại một model trong mỗi tác vụ GPU; không thêm dependencies.

```text
baseline_context/
├── schema.py
├── graph_builder.py
├── Reasoning.py
├── evaluate.py
├── tests/
└── outputs/en/             # IT/NL ở outputs/it/ và outputs/nl/
    ├── context_graphs_en_test_v8.jsonl
    ├── predictions_en_test_v8.jsonl
    └── predictions_en_test_v8_evaluation/
        ├── metrics.json
        └── cases.csv
```

Graph record có `schema_version`, `video_key`, `status`, objects/facts/alias_edges, source fields, coverage, config và attempts. Prediction có sample ID, video key, comment, graph sử dụng, target/gold để audit, mode/fallback, config và attempts. Mẫu thiếu prediction hoặc failed vẫn nằm trong mẫu số từng ngôn ngữ: EN 107, IT 119, NL 170.

Resume chỉ bỏ qua record ok; kiểm tra schema và config. Prediction resume còn kiểm tra comment/context hash và hash file graph để tránh giữ dự đoán khi graph đã thay đổi. Nếu dựng lại graph hoặc đổi config, chọn file prediction mới hoặc dùng `--no-resume` để ghi lại file chỉ định.

V1 gửi nguyên vẹn cả hai trường trong một lần generation; không truncate hoặc chunk tự động. Input vượt context window được lưu failed, không tuyên bố đã trích đầy đủ; raw fallback quá dài cũng có thể failed. `coverage.input_truncated=false` chỉ mô tả input đã gửi, không chứng minh tất cả claim đã được model trích.

So với `baseline/`, nhánh này thay đổi cả biểu diễn graph **và** việc giữ comment nguyên văn. Chênh lệch điểm là của hai pipeline, chưa cô lập riêng tác dụng tách comment. Chưa có điểm inference mới; không dùng điểm hypergraph lịch sử làm điểm của nhánh này.

Đọc [guide chạy HPC](README_HPC_RUN_GUIDE.md). Test không tải model:

Hai nhánh dùng chung `src/baseline/pipeline.py`, được submit qua `scripts/submit_baselines.sh`; script Slurm theo từng bước đã được dọn khỏi nhánh hiện tại. Muốn debug một bước, dùng `python -m baseline_context.graph_builder` hoặc `python -m baseline_context.Reasoning` với arguments tương ứng.

```bash
python -m unittest discover -s baseline_context/tests -v
```
