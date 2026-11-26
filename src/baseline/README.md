# Baseline Qwen 14B với graph thường

Before running commands, load the source path from the repository root: `. .\scripts\env.ps1` (PowerShell) or `source scripts/env.sh` (Bash). See the [module map](../README.md).

## Pipeline

1. Đọc test v8 của EN/IT/NL trong `archive/`, chọn bằng `--language en|it|nl`, chỉ lấy `stereotype=yes`: EN 107, IT 119, NL 170 mẫu.
2. Qwen2.5-14B trích graph entity–relation bằng prompt tổng quát, không biết nhãn target.
3. Cùng model đọc graph và định nghĩa nhãn để dự đoán target zero-shot.
4. Lưu graph, prediction, raw output của từng lần thử và cấu hình generation. Chấm toàn bộ subset, kể cả mẫu dựng graph hoặc reasoning thất bại.

```text
TITLE + DESCRIPTION + COMMENT
              ↓ generic extraction
     nodes + binary relation edges
              ↓ label definitions + Qwen 14B
     individual_<codes> / group_<codes>
```

Graph gồm node `id,text` và cạnh `id,source,relation,target,field`. Mỗi cạnh là một bộ `(subject, relation, object)` nối hai node. `field` chỉ ghi quan hệ đến từ title/description/comment để reasoning biết ngữ cảnh phát ngôn.

Ví dụ định dạng độc lập với task:

```json
{"nodes":[{"id":"N1","text":"Alice"},{"id":"N2","text":"book"}],"edges":[{"id":"R1","source":"N1","relation":"reads","target":"N2","field":"comment"}]}
```

Không dùng proposition node, hyperedge, participant roles, loại node IDENTITY, quy tắc bắt buộc ưu tiên COMMENT hay lọc exact evidence span của bản phương pháp cũ. Prompt chỉ yêu cầu thực thể và quan hệ được văn bản hỗ trợ; đồng tham chiếu rõ ràng được xử lý theo cách trích quan hệ thông thường. Validator kiểm tra schema, ID, đầu mút và tên field; không tự sửa hoặc âm thầm xóa cạnh sai. Graph rỗng hoặc JSON sai sau các lần thử được lưu là lỗi, không bịa graph thay thế.

## Reasoning và nhãn

`individual_`: công kích người cụ thể. `group_`: công kích nhóm danh tính hoặc thành viên nói chung. Các mã: `l` lesbian, `g` gay, `b` bisexual, `t` transgender, `q` queer/questioning, `i` intersex, `a` asexual, `nb` non-binary, `lgbtqia+` cộng đồng rộng. Mã umbrella không đồng nghĩa với liệt kê mọi mã riêng. Nhãn đa danh tính dùng một prefix và các mã theo thứ tự `l,g,b,t,q,i,a,nb,lgbtqia+`.

Vì subset đã biết là hateful, không cho nhãn `none`. Reasoning trả `target`, `evidence_edge_ids`, `explanation`. Tập nhãn được sinh từ schema, không lấy từ gold test. Gold chỉ được ghép vào bản ghi sau inference để kiểm tra. Văn bản gốc vẫn lưu trong graph artifact cho audit, nhưng không được đưa vào prompt reasoning.

## Cấu hình và artifacts

Output mặc định của CLI tách theo `outputs/en/`, `outputs/it/`, `outputs/nl/`. Bộ chạy khuyến nghị thêm RUN_TAG bên dưới mỗi ngôn ngữ để giữ các experiment riêng. `--language` chọn đúng test trong archive folder/ZIP; đường dẫn TSV test tường minh có thể tự xác định ngôn ngữ. Nếu chỉ truyền archive thì mặc định EN. Dùng `RUN_TAG=review_v2 bash scripts/submit_baselines.sh` để chạy cả ba ngôn ngữ và cả hai baseline theo [guide](../../docs/README_HPC_RUN_GUIDE.md).

Hai bước dùng `Qwen/Qwen2.5-14B-Instruct`, NF4 4-bit, seed 42, một lần retry. Bộ chạy mới dùng graph 4096/reasoning 512 tokens cho cả hai nhánh; standalone graph CLI vẫn default 2048 nếu tự gọi. Sampling temperature 0.7, top-p 0.8, top-k 20; seed riêng theo sample/attempt để resume không phụ thuộc các sample đã skip. Không fine-tune, retrieval hay few-shot theo ví dụ test. Dependency không đổi.

- `outputs/en/graphs_en_test_v8.jsonl`: graph, input text, model, schema/version, attempts và cấu hình.
- `outputs/en/predictions_en_test_v8.jsonl`: graph đầu vào, dự đoán hoặc lỗi, gold dùng để audit, attempts và cấu hình.
- `outputs/en/predictions_en_test_v8_evaluation/metrics.json`: điểm trên toàn bộ subset.
- `outputs/en/predictions_en_test_v8_evaluation/cases.csv`: mỗi ID một dòng, có cả lỗi/thiếu.

Resume kiểm tra schema, config, prompt hash và input hash trước khi bỏ qua ID ok. Prediction còn gắn với graph artifact; pipeline giữ graph frozen sau khi prediction bắt đầu. Dòng cuối bị ghi đứt có thể backup/khôi phục; JSON sai giữa file bị từ chối. Khi đổi prompt/model/budget, chọn RUN_TAG mới. Seed theo sample/attempt tránh RNG drift do skip ID, nhưng khác GPU/library version vẫn có thể ảnh hưởng kết quả.

## Phạm vi so sánh

Đây là baseline **graph thường + LLM**, vẫn có bước chuyển text thành graph có thể làm mất thông tin. Muốn so sánh phương pháp, giữ cùng split, model, input fields, định nghĩa nhãn, cấu hình generation, retry và cách tính lỗi; thay biểu diễn graph. Prompt dựng graph cần khác để khớp schema, vì thế đây là so sánh hai pipeline, không cô lập hoàn toàn một yếu tố cấu trúc. Có thể bổ sung direct-text baseline trong thí nghiệm khác để đo riêng mất mát do dựng graph; chưa triển khai nhánh đó ở đây.

Validator không chứng minh quan hệ đúng về ngữ nghĩa. Graph thường có thể bỏ mất ngữ dụng, mỉa mai hoặc quan hệ nhiều đối tượng. Không có kết quả mới trước khi chạy lại. EN test hiện là split nội bộ, không phải official test; các phân tích trước đã đọc test này nên không coi lần chạy tiếp theo là đánh giá trên test chưa từng quan sát.
