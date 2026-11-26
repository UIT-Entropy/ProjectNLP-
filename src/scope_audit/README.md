# Scope audit — toàn bộ TRAIN, không tự xóa mẫu

Before running commands, load the source path from the repository root: `. .\scripts\env.ps1` (PowerShell) or `source scripts/env.sh` (Bash). See the [module map](../README.md).

Đọc cả EN/IT/NL `*_train.tsv` gốc, không dùng danh sách loại tạm của data_curation và không lọc stereotype. Dataset hiện tại là hate-only; nếu gặp non-hate/target none hoặc dữ liệu hỏng, dừng và báo thay vì âm thầm bỏ. Chỉ dùng prefix individual/group; không audit identity trong giai đoạn này.

## Phương pháp

- Gộp connected components của cùng title+description hoặc comment trùng sau casefold/chuẩn hóa khoảng trắng. Gom trước khi chia fold, kể cả trùng xuyên ngôn ngữ. Nhóm cùng video được nhận diện bằng textual context, không có video ID gốc; không bảo đảm phát hiện mọi phiên bản dịch/near-duplicate.
- Ba folds xấp xỉ cân bằng theo ngôn ngữ/scope trong giới hạn nhóm. Không đưa context/comment cùng nhóm vào cả fit và held-out.
- Hai encoder đa ngôn ngữ XLM-R và mDeBERTa, revision pin từ config cũ. Mỗi encoder train 3 epochs cố định trên 2 folds và dự đoán fold còn lại sau từng epoch. Sáu lượt fit chạy tuần tự trong **một job**, không array.
- Không dùng held-out gold để chọn epoch/early stopping. Không đọc VAL/TEST. Đây là lịch sử dự đoán **ngoài fold**, không phải nguyên bản Dataset Cartography trên training examples.
- Xếp hạng bằng `1 - mean P(gold scope)` từ epoch cuối của các detector. Giữ thêm độ bất đồng qua epoch và khoảng chênh detector.
- `high_priority_review`: cả hai detector có xác suất raw cho nhãn ngược ≥0.8, và ≥80% dự đoán model×epoch phản đối gold. Đây là ngưỡng khởi đầu chưa được validation, không phải xác suất gold sai 80%. Các detector có thể chung thiên lệch.
- `disagreement_review`: nhãn từ mean probability khác gold nhưng chưa đủ điều kiện trên. `not_flagged` không chứng minh gold đúng. Không ép loại một tỷ lệ cố định.
- Mặc định không Cleanlab: đây là baseline xếp hạng OOF, không gọi nó là Confident Learning. Có thể bật `cleanlab=true` trong config **trước prepare** để thêm cột Cleanlab issue nếu thư viện đã được cài; thiếu thư viện sẽ báo lỗi, không fallback âm thầm. Nhãn thừa/thiếu hiếm và imbalance có thể gây sai ở cả detector lẫn Cleanlab.

Input dùng comment trước, title và description có token budget, comment dài chia windows để giữ đuôi. Report tokenization ghi phần context bị cắt. Loss không class-weight để tránh biến xác suất thành posterior theo một prior được reweight mà không báo; xác suất vẫn chưa được calibration.

## Chuẩn bị local

```powershell
E:
cd E:\qwen_graph_builder
python -B -m unittest scope_audit.test_core
python -B -m scope_audit.core prepare --run runs/scope_audit/scope_all_train_v1
```

Prepare không train, không cần GPU, không gọi API. `data_report.json` phải có toàn bộ 2.544 TRAIN (EN 1.107, IT 786, NL 651), gồm cả stereotype=no. Nếu folder tồn tại, verify/resume hoặc chọn tag mới; không ghi đè run.

## Chạy trên HPC

Upload code/data cần thiết tới project hiện có; không upload `.env`. Các dependency model giữ như scope_ensemble (torch, transformers, sentencepiece và tokenizer dependencies đã có). Không cài lại/nâng venv chung tự động.

```powershell
ssh -i "$env:USERPROFILE\.ssh\id_ed25519" phuocnth@hpc.uit.edu.vn
```

Trên HPC **prepare lại tại đó** để manifest phản ánh đường dẫn/môi trường project trên HPC, không chép manifest local chứa path Windows rồi dùng nguyên:

```bash
cd /datastore/$USER/projects/qwen_graph_builder
source /datastore/$USER/venv/bin/activate
mkdir -p logs
python -B -m scope_audit.core prepare --run runs/scope_audit/scope_all_train_v1
sbatch scripts/run_scope_audit.sh
```

Chỉ submit một lần, ghi job ID. Nếu không thấy phản hồi, kiểm tra queue trước khi submit thêm. Script có file lock chặn hai writer cùng run. Không hủy job khác. Request 12 giờ là cấu hình, không phải dự báo runtime; vẫn phụ thuộc giới hạn Slurm.

```bash
squeue -u "$USER"
tail -f logs/scope_audit_JOBID.out
```

Hoàn thành từng model×fold được kiểm tra hash và skip khi resume. Nếu bị ngắt giữa fold thì train lại fold đó từ đầu, không giả vờ resume optimizer. Không lưu weights lớn; giữ provenance và lịch sử xác suất. Chưa chạy GPU trong quá trình triển khai local.

## Đầu ra

- `data_report.json`: số mẫu/ngôn ngữ/scope/stereotype và phân bố fold.
- `ranked_samples.csv`: mọi mẫu TRAIN, xếp hạng nghi vấn; đầy đủ triple, gold, suggested scope, fold, score và cờ review.
- `ranked_samples.json`: thêm xác suất từng detector.
- `suspects.json`: các mẫu cần review, giữ nguyên gold/identity, không phải danh sách đã xác nhận nhãn sai.
- `results.json`: OOF scope metrics và số cờ review. Điểm này đánh giá detector trên gold TRAIN ngoài fold, chưa chứng minh filtering cải thiện downstream.
- `REPORT.md`: top 100 nghi vấn để đọc nhanh.

Sau review mới quyết định lọc huấn luyện và so sánh với train nguyên bản/random-drop. Không thay VAL/TEST để tăng điểm, không dùng threshold/flags này như đóng góp đã được chứng minh. Một mô hình có thể tự tin sai, nhất là minority scope trong context lạ.
