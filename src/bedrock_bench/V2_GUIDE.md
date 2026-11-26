# v2 — Zero-shot Direct và CoT

Run v1 được giữ nguyên. Không đổi tên Structured rationale cũ thành CoT, không ghi đè 396 prediction Direct đã có, không sửa gold. Entrypoint mới: **`python -B -m bedrock_bench.v2`**. Entrypoint `bedrock_bench.bench` vẫn là v1 để giữ provenance.

## Đã thay đổi gì?

- Direct và CoT dùng cùng phần định nghĩa nhãn, cùng quy tắc chọn scope/identity, cùng input và output-token cap. Khác phần yêu cầu output.
- Direct: JSON hợp lệ chỉ có `scope`, `identities`; ví dụ dùng giá trị thật, không dùng chuỗi `individual or group` như một nhãn.
- CoT: bản phân tích quyết định ngắn theo ba mục TARGET → SCOPE → IDENTITIES, tối đa hai câu/mục; JSON hai trường nằm ở dòng cuối. Không yêu cầu nội bộ suy luận dài. Model reasoningContent do provider trả được giữ riêng trong raw output.
- Parser chỉ lấy JSON dòng cuối cho CoT; không đoán nhãn từ phần giải thích hoặc sửa nhãn sai. Phần phân tích nằm ở `output.decision_analysis`. Thiếu giải thích được ghi flag riêng, không xóa nhãn hợp lệ.
- Nội dung rõ hơn về multilabel; q là queer, lgbtqia+ là cộng đồng rộng; hai code có thể cùng tồn tại nếu có evidence. Không tự động thêm hoặc xóa code umbrella. Không bắt model match từ khóa literal khi identity được context xác định.
- Không chèn câu, ID hoặc đáp án từ test vào prompt. Không thêm few-shot: vẫn zero-shot.
- F1 cuối trong results.csv để trống khi chưa đủ dữ liệu. Các cột `progress_*` chỉ tính trên câu đã attempted, gồm cả lỗi, không tính câu chưa gọi thành sai. Đây là tiến độ, có thể chỉ gồm một ngôn ngữ và không đại diện toàn tập.

Đọc prompt đầy đủ ở `runs/bedrock_bench/teacher_matrix_v2_val/prompts.json` hoặc `teacher_matrix_v2_test/prompts.json`. Ảnh chụp prompt text dễ copy nằm ở `prompts/bedrock/v2/`.

## Vì sao v1 thấp?

Phân tích ở `analysis/bedrock_bench/deepseek_direct_v1/`: 396 output hợp lệ, 49 scope errors, 144 identity-set errors, 127 câu đúng scope nhưng sai identity. q recall 0 trên 22 gold samples; lgbtqia+ có 57 false negatives. Không thể quy toàn bộ cho prompt: có ranh giới taxonomy và gold cần đối chiếu. Không ép universal rules từ các ca test.

Quan trọng: prompt được sửa **sau khi đã xem lỗi TEST v1**. Đây là phát triển exploratory, không được báo kết quả test v2 như một đánh giá hoàn toàn chưa nhìn. Dùng validation để quyết định model/prompt tiếp theo; không tự train từ test.

## Thực thi

Đã prepare offline hai run, **chưa gọi API hoặc khởi động lại worker**:

- Validation: 422 câu EN/IT/NL → `teacher_matrix_v2_val`.
- Test: 396 câu như baseline → `teacher_matrix_v2_test`.

PowerShell, không cần GPU/HPC:

```powershell
E:
cd E:\qwen_graph_builder

# Kiểm tra offline:
python -B -m unittest bedrock_bench.test_v2 bedrock_bench.test_bench

# Chỉ khi muốn gọi API: thử DeepSeek Direct trên validation trước.
python -B -m bedrock_bench.v2 run --run runs/bedrock_bench/teacher_matrix_v2_val --experiment deepseek_v32_direct --max-usd 25 --max-requests 5

# DeepSeek CoT trên validation, test kết nối/parser 5 câu:
python -B -m bedrock_bench.v2 run --run runs/bedrock_bench/teacher_matrix_v2_val --experiment deepseek_v32_cot --max-usd 25 --max-requests 5

# Nếu đã chốt thực nghiệm: chạy đủ sáu nhánh tuần tự, tổng cap 25 USD/run.
python -B -m bedrock_bench.v2 run --run runs/bedrock_bench/teacher_matrix_v2_val --max-usd 25
```

Test dùng cùng lệnh nhưng đổi path thành `teacher_matrix_v2_test`. Giá/cap/region giữ Sydney như v1; không gọi Claude. Qwen7B LoRA vẫn WAITING_EXTERNAL. Dự toán mới nằm trong từng run/cost_estimate.json. Cap là tổng run, không phải số dư AWS; hai run có cap riêng, cộng chi phí cả hai khi quản lý credit.

Không tái sử dụng điểm Direct v1 rồi ghi là Direct v2: prompt đã thay đổi nên là hai điều kiện khác nhau. Muốn ablation chỉ thay output mode mà giữ prompt cũ thì đó là một thí nghiệm khác cần ghi rõ.
