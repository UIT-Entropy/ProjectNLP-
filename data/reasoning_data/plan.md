# Hướng dẫn sinh và nhận supervision

Protocol hiện tại: **rationale_v2**, guideline giữ nguyên `guideline_v1.txt`.
Free và structured cùng yêu cầu bằng chứng và giới hạn 90 từ, chỉ khác cách trình
bày. Đây là giải thích ngắn, không yêu cầu quá trình suy nghĩ nội bộ dài.

## Chuẩn bị bởi người giữ dữ liệu

Mở PowerShell trên máy có repo và dữ liệu được phép sử dụng:

```powershell
E:
cd E:\qwen_graph_builder
. .\scripts\env.ps1
python -B -m data_curation.task_c_data --verify

# Thay bằng model/effort thực tế đã thống nhất với các thành viên.
$teacherModel = "TEN_MODEL_THUC_TE"
$teacherEffort = "MUC_EFFORT_THUC_TE"
python -B -m data_curation.rationale_protocol prepare --condition structured --model "$teacherModel" --interface codex --effort "$teacherEffort" --out data/reasoning_data/v2/train_structured
python -B -m data_curation.rationale_protocol prepare --condition free --model "$teacherModel" --interface codex --effort "$teacherEffort" --out data/reasoning_data/v2/train_free
```

Nếu chưa có export, chạy `python -B -m data_curation.task_c_data` một lần trước
`--verify`. Nếu verify báo khác, kiểm tra source trước, không chia lại split.
Prepare không gọi API, tải model, sinh prediction hoặc ghi đè package cũ.

Mặc định mỗi package chứa toàn bộ TRAIN, không phải batch 5 mẫu. Chỉ gửi package
cho thành viên có quyền với dữ liệu. Không gửi cả repo/archive/manifest gold vào
phiên sinh. Package gồm:

```text
input.json          ID + title + description + comment, không gold/subtype
prompt.txt          Guideline + yêu cầu chung + format theo condition
manifest.json       ID, count, split, cấu hình dự kiến và SHA-256
```

Muốn sinh cả ba split cho giai đoạn sau, thêm `--split all` và dùng thư mục mới.
Điều đó không cho phép dùng val/test để SFT nội bộ. Trong vòng hiện tại giao train
trước; package `--split val`/`--split test` là evaluation artifacts. Official test
không đưa vào nguồn export này.

## Tin nhắn giao cho bạn dùng Codex

Gửi package của MỘT condition vào workspace chỉ chứa package đó, mở phiên mới:

> Đọc prompt.txt trong package và dùng nó để xử lý toàn bộ input.json. manifest.json
> cho biết ID và số lượng cần hoàn thành. Chỉ dùng các file trong package, không
> tra web, đọc gold hay prediction khác. Lưu predictions.jsonl và generation_log.json
> trong package. Có thể chia nội bộ thành các đoạn để lưu tiến độ, không yêu cầu
> tôi chia batch thủ công. Đọc và giải thích riêng từng ID; không tạo lời giải
> bằng regex, sao chép template cho mọi câu hoặc điền nhãn mặc định. Nếu chưa xong,
> báo đúng số còn thiếu. Model/effort phải khớp cấu hình đã thống nhất; nếu khác
> hãy dừng và báo lại để tạo package mới.

Người vận hành ghi model, effort, giao diện và thời gian thực tế vào log; không
để mô hình đoán danh tính của nó. Manifest ghi cấu hình dự kiến, không chứng minh
model thực tế đã chạy. Chỉ resume cùng condition/cấu hình. Không xem structured
rồi viết lại thành free. Các thành viên dùng tài khoản riêng đúng quyền sử dụng.

Pilot 30 ID TRAIN (10 mỗi ngôn ngữ) trước khi sinh toàn bộ. Dùng hai lệnh prepare
ở trên, thêm `--pilot-per-language 10 --seed 42`, đổi `--out` thành
`data/reasoning_data/v2/pilot_structured` / `data/reasoning_data/v2/pilot_free`.
Code chọn cùng ID cho hai condition và lưu danh sách; không chọn theo prediction
đẹp. Kiểm tra thủ công quote, referent, scope và từng identity. Nếu sửa prompt
thì tạo phiên bản/package mới, không trộn output cũ. Pilot chưa loại trừ các ID
trùng video nhau; mục đích là kiểm tra chất lượng generation, không ước lượng test.

## Nhận output và kiểm tra

```powershell
E:
cd E:\qwen_graph_builder
. .\scripts\env.ps1
python -B -m data_curation.rationale_protocol validate --package data/reasoning_data/v2/train_structured
python -B -m data_curation.rationale_protocol validate --package data/reasoning_data/v2/train_free
```

Validator lưu `validation.json`: hash input/prompt, ID thiếu/trùng, schema, nhãn,
giới hạn từ và quote nguyên văn ở đúng field. Missing/invalid trả exit code 1;
raw output không bị sửa. Identity order không ảnh hưởng. Quote có thật chưa chứng
minh interpretation đúng; báo cáo luôn có `semantic_verification=false`.

Record có review_reason cần review dù schema hợp lệ. Người giữ gold join theo ID
sau khi nhận output; không gửi đáp án cho teacher để hợp thức hóa rationale.
Giữ raw output, log và review riêng.

## Dùng cho thí nghiệm

- Free/structured cùng teacher/settings/ID/evidence budget, khác bố cục.
- Rationale sai hoặc mâu thuẫn gold chưa phân xử: bỏ auxiliary rationale, giữ
  mẫu học gold label trong bảng chính.
- S2/S3 dùng giao tập ID qua basic checks; S4/S5 dùng cùng tập ID sau screening.
  Kiểm tra tác động lên nhãn hiếm trước khi chốt mask.
- SFT nội bộ chỉ nhận train IDs. Package all phải join manifest và lọc train bằng
  code, không đưa trực tiếp vào trainer. Val/test gold và mẫu số giữ nguyên.

Xem [protocol thí nghiệm](../../docs/EXPERIMENT_PROTOCOL.md). Trainer joint và
bước tạo auxiliary mask chưa triển khai trong workflow mới; chưa có lệnh SFT
hay Slurm chạy ma trận. Các trainer scope lịch sử không thay thế trainer joint.

## Phiên bản và riêng tư

`generate_free.txt`/`generate_structured.txt` là v1 lịch sử. Không sửa output v1
thành v2 rồi coi như sinh bằng prompt mới. `data/reasoning_data/` chỉ commit file
kế hoạch này; package/prediction/review nằm local, không push repo công khai.
