# Cách đọc kết quả và các phương pháp

## Bài toán đang đo

Mỗi đầu vào là comment cùng title và description của video. Model dự đoán phạm vi đối tượng bị công kích: `individual` (cá nhân cụ thể) hoặc `group` (nhóm). Đây là phân loại scope trên dữ liệu đã lọc, không phải phân loại hate/non-hate. Nhãn được chấm theo gold của dataset; trường hợp khó vẫn cần review quy tắc annotation.

TRAIN dùng để cập nhật trọng số model. Validation (`val`, dev) dùng chọn checkpoint/cấu hình. TEST dùng báo cáo khả năng dự đoán trên dữ liệu không tham gia cập nhật trọng số. Test hiện tại đã được xem qua nhiều vòng phát triển nên là đánh giá exploratory, chưa phải test xác nhận hoàn toàn độc lập với quá trình ra quyết định.

## Từ điển cột results.csv

Các metric lưu dưới dạng **0–1**: `0.8223` tương đương **82,23%**. Cột lỗi và số epoch là số đếm. Ô trống nghĩa là không có hoặc không áp dụng, không phải bằng 0.

| Cột | Ý nghĩa | Cách đọc |
|---|---|---|
| `run` | Đợt thí nghiệm | Cùng tên phương pháp ở hai run chưa chắc có cùng lịch học/inference |
| `experiment` | Cấu hình cụ thể | Đọc cùng mô tả phương pháp bên dưới và `config.json` |
| `status` | Trạng thái | `PENDING`: chưa chạy; `RUNNING`: đang chạy; `COMPLETED`: hoàn tất; `FAILED`: lỗi; `SKIPPED`: không đủ điều kiện chạy |
| `seed` | Seed khởi tạo và lấy mẫu | So sánh cùng seed để giảm một nguồn dao động; không bảo đảm hai lần chạy hoàn toàn giống nhau |
| `best_epoch` | Epoch checkpoint được validation chọn | `0` ở adaptation cũ nghĩa là giữ checkpoint cha trước khi fine-tune; không phải thiếu kết quả |
| `val_mean_language_f1` | Trung bình Macro-F1 validation của các ngôn ngữ được đánh giá | Nếu đủ EN/IT/NL: `(F1_EN + F1_IT + F1_NL)/3`; mỗi ngôn ngữ có trọng số bằng nhau |
| `test_pooled_f1` | Macro-F1 sau khi gộp mọi mẫu test của cấu hình | Gộp confusion counts trước rồi tính F1; khác trung bình ba F1 ngôn ngữ |
| `test_accuracy` | Tỷ lệ mẫu test dự đoán đúng | Số đúng / số mẫu; có thể cao dù lớp ít mẫu được dự đoán kém |
| `en_f1` | Test Macro-F1 tiếng Anh | Tính riêng các mẫu EN |
| `it_f1` | Test Macro-F1 tiếng Ý | Tính riêng các mẫu IT |
| `nl_f1` | Test Macro-F1 tiếng Hà Lan | Tính riêng các mẫu NL |
| `individual_f1` | F1 của lớp cá nhân trên test của cấu hình | Kết hợp precision và recall khi coi individual là lớp cần tìm |
| `group_f1` | F1 của lớp nhóm trên test của cấu hình | Tương tự cho group |
| `individual_to_group` | Số mẫu gold individual bị đoán group | Một hướng nhầm nhãn |
| `group_to_individual` | Số mẫu gold group bị đoán individual | Hướng nhầm ngược lại; cộng hai cột này ra tổng lỗi |
| `artifact_dir` | Thư mục kết quả gốc | Có config, prediction, metric và checkpoint nếu còn lưu trên máy đó |
| `error` | Lý do lỗi hoặc bỏ qua | Ví dụ chưa có annotation TRAIN đã review |

Lưu ý: cấu hình mono chỉ đánh giá một ngôn ngữ thì `val_mean_language_f1` chính là validation Macro-F1 của ngôn ngữ đó, và `test_pooled_f1` chỉ tính test ngôn ngữ đó. Không so trực tiếp như thể nó đã được chấm trên cả ba ngôn ngữ. Dùng các dòng `combined` để so hệ thống đủ EN/IT/NL.

## Accuracy, precision, recall và F1

Với một lớp đang xét:

- **Precision** = số dự đoán đúng lớp đó / tổng số model dự đoán là lớp đó.
- **Recall** = số dự đoán đúng lớp đó / tổng số mẫu thực sự thuộc lớp đó.
- **F1** = `2 × precision × recall / (precision + recall)`.
- **Macro-F1** = `(F1_individual + F1_group)/2`, cho hai lớp trọng số bằng nhau.

Test đủ ba ngôn ngữ có 396 mẫu: 103 individual, 293 group. Nếu luôn đoán group, accuracy đã là `293/396 = 73,99%`, nhưng không tìm được cá nhân nào. Vì vậy accuracy cần đọc cùng Macro-F1 và F1 từng lớp.

Ví dụ baseline mới `multi_baseline` trong `scope_trials_v1`:

| Gold ↓ / Prediction → | individual | group |
|---|---:|---:|
| individual | 78 | 25 |
| group | 30 | 263 |

Accuracy = `(78+263)/396 = 86,11%`. F1 individual = `2×78/(2×78+25+30) = 73,93%`; F1 group = `2×263/(2×263+25+30) = 90,53%`. Pooled Macro-F1 = **82,23%**.

Trong khi đó, test mean-language F1 của cùng cấu hình là `(76,83 + 86,65 + 81,94)/3 ≈ 81,81%`. Hai cách gộp đều hợp lệ nhưng trả lời hai câu hỏi khác nhau: pooled đo toàn bộ tập; mean-language cho mỗi ngôn ngữ vai trò ngang nhau. Registry hiện lưu mean-language ở validation và pooled ở test, nên **không lấy hai cột đó trừ nhau để gọi là generalization gap**. Muốn đo gap, dùng cùng cách tính trong `metrics.json`.

## Các phương pháp đã thử

| Tên/family | Làm gì | Kiểm tra điều gì / giới hạn |
|---|---|---|
| `multi_baseline`, `multilingual/deberta` | Một mDeBERTa học TRAIN gộp EN/IT/NL với cross-entropy có class weights | Mốc multilingual; phải xem run vì lịch học khác nhau |
| `deberta` | Backbone multilingual mDeBERTa-v3-base | Một thành viên ensemble cũ |
| `roberta` | XLM-RoBERTa-base | Tên ngắn trong code là roberta, không phải RoBERTa chỉ tiếng Anh |
| `modernbert` | mmBERT-base multilingual, thuộc họ ModernBERT | Một backbone khác trong ensemble |
| `mono_*` | Một model riêng học một ngôn ngữ | Dataset nhỏ hơn multilingual; lịch cũ chưa khớp số update |
| `mono_update_*` | Mono nhưng khớp 96 optimizer updates/epoch với multilingual | Kiểm soát số bước, không tạo thêm dữ liệu độc lập |
| `multi_size_*` | TRAIN multilingual được lấy mẫu với tổng số mẫu bằng TRAIN mono tương ứng | Kiểm soát kích thước dữ liệu; validation chọn theo ngôn ngữ ghi trong config |
| `adapt_*` | Khởi tạo từ checkpoint multilingual rồi fine-tune riêng từng ngôn ngữ | Domain/language adaptation; có thể giữ epoch 0 nếu fine-tune không tốt hơn trên val |
| `*_combined`, `combined/*` | Ghép prediction từ model riêng cho từng ngôn ngữ | EN dùng model EN, IT dùng IT, NL dùng NL; không phải vote nhiều model cho cùng câu |
| `hard_replay`, `replay_seed_*` | Lặp thêm có giới hạn các TRAIN examples khó theo grouped OOF | Giữ gold; không tự sửa nhãn; không phải thêm dữ liệu mới |
| `supervised_contrastive` | Thêm loss kéo embedding cùng nhãn gần nhau, khác nhãn xa nhau | Nhãn chỉ là scope; chưa trực tiếp giám sát người bị công kích |
| `replay_contrastive` | Kết hợp replay và supervised contrastive | Cần đối chiếu cả hai thành phần riêng để biết lợi ích đến từ đâu |
| `comment_only` | Chỉ giữ nội dung comment, xóa nội dung title/description | Ablation đo đóng góp context |
| `longer_description` | Tăng budget description từ 96 lên 192 token | Context dài hơn cũng làm giảm budget comment mỗi window; không chỉ tăng tổng thông tin |
| `baseline_seed_*` | Cùng baseline, đổi seed | Đo dao động huấn luyện, không phải phương pháp mới |
| `reference_fp32/*` | Đánh giá lại checkpoint cũ bằng FP32 batch 1 | Không train model mới; kiểm tra sai lệch inference |
| `ensemble/hard_majority_vote` | Mỗi backbone bỏ một phiếu nhãn; lấy đa số | Không dùng độ tự tin của từng model |
| `ensemble/equal_soft_vote` | Trung bình xác suất group từ ba backbone rồi dùng threshold | Mỗi model có trọng số bằng nhau |
| `ensemble/optimized_soft_vote` | Chọn trọng số xác suất và threshold bằng validation | Không tối ưu trên test; có thể không chuyển tốt sang test |
| `ensemble/train_majority_baseline` | Luôn dự đoán lớp nhiều nhất trong TRAIN | Mốc đơn giản để nhận biết lợi ích vượt mất cân bằng lớp |
| `validation_selected_system` | Chọn strategy theo từng ngôn ngữ bằng validation trong suite cũ | Khác với chọn một ứng viên global trong suite mới |

`OOF` nghĩa là dự đoán mỗi mẫu TRAIN bằng model không học mẫu đó. Ở suite trước, các mẫu cùng context được giữ chung fold để giảm rò rỉ context. Xác suất OOF thấp theo gold chỉ là tín hiệu ưu tiên review, không chứng minh gold sai.

## Các phương pháp mới trong scope_fixes

| Family | Can thiệp | Giả thuyết |
|---|---|---|
| `control_3ep_seed_*` | Tối đa 3 epoch, class-weight power 1 | Đối chứng cùng engine mới |
| `long_8ep_seed_*` | Tối đa 8 epoch, early stopping patience 3 | Kiểm tra lịch cũ có dừng quá sớm không |
| `long_sqrt_weights_seed_*` | Lịch dài, lấy căn bậc hai inverse-frequency class weight, rồi chuẩn hóa mean weight về 1 | Giảm sức bù cho lớp ít mẫu |
| `long_unweighted_seed_*` | Lịch dài, hai class weights đều 1 | Kiểm tra tác động của class weighting |
| `reviewed_pair_seed_42` | CE cộng margin loss trên cặp TRAIN individual/group đã duyệt | Dạy ranh giới scope; không chạy nếu chưa có pair annotation |
| `reviewed_evidence_seed_42` | CE cộng token evidence loss bằng head phụ, annotation chưa biết được mask | Bổ sung supervision evidence; không tự có rationale và chưa chắc evidence trùng target span |

Inverse-frequency weight gốc là `N/(2×n_class)`: lớp ít mẫu nhận trọng số lớn hơn. Class weights tác động loss khi train, không đổi gold và không phải ensemble weights. Cả ba seed 42/17/123 được chạy cho bốn family chính. Pair/evidence hiện chỉ seed 42 nếu đủ annotation.

`patience=3` nghĩa là dừng sau ba epoch liên tiếp không cải thiện objective validation. `best_epoch` có thể nhỏ hơn số epoch đã chạy. Lịch 3 và 8 epoch khởi tạo lại từ pretrained, có lịch learning rate khác nhau; không phải đơn giản nối thêm 5 epoch lên checkpoint cũ.

## Cách kết luận từ bảng

Suite mới bổ sung các dòng ensemble FP32 sau:

| Tên | Quy tắc |
|---|---|
| `old_equal_fp32` | Ba backbone cũ, trung bình xác suất, threshold 0,5 |
| `old_val_weighted_fp32` | Ba backbone cũ, trọng số grid 0,1 và threshold chọn bằng validation |
| `all_equal_fp32` | Trung bình mọi ứng viên hoàn tất, gồm các seed/cấu hình mới và ba backbone cũ; có thể bị model yếu kéo xuống |
| `validation_greedy_fp32` | Bắt đầu từ ứng viên val tốt nhất, thêm một model nếu trung bình xác suất tăng val F1; tối đa 5 thành viên |

Greedy tối ưu val F1 chứ không trực tiếp tối đa hóa sự khác nhau giữa các model. `validation_error_overlap.json` hỗ trợ xem lỗi bổ sung. Không dùng test để chọn thành viên. Nhiều lần thử trên cùng val vẫn có thể overfit val.

1. So cùng phạm vi test, preprocessing và inference policy; BF16 cũ và FP32 mới có thể đổi prediction.
2. Chọn checkpoint/cấu hình bằng validation. Không chọn seed có test cao nhất rồi coi đó là kết quả đại diện.
3. Báo trung bình và độ lệch chuẩn qua seed cùng metric. Chênh nhỏ hơn dao động seed chưa phải bằng chứng cải thiện chắc chắn.
4. Đọc F1 individual và hai hướng lỗi, không chỉ accuracy.
5. Đọc train và val **cùng metric** theo epoch để đánh giá overfit/underfit; loss giảm riêng lẻ chưa đủ kết luận.
6. Các ô `SKIPPED`/trống không phải thử nghiệm thất bại về chất lượng: có thể phương pháp chưa được chạy.
