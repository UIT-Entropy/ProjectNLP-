# Thiết kế thí nghiệm phân loại đối tượng

Trạng thái: kế hoạch cho vòng thí nghiệm mới, không phải báo cáo kết quả. Workflow
prompt/generation v2 đã có; trainer joint và runner toàn ma trận chưa có. Các
script/API lịch sử không tự chuyển sang protocol này.

## Câu chuyện và câu hỏi

Từ lỗi xác định đối tượng và suy rộng identity, kiểm tra liệu supervision ngắn có
bằng chứng, tổ chức thành quan sát → bằng chứng → quyết định, có giúp distill sang
student nhỏ hơn hay không. Chất lượng supervision là một biến độc lập, không mặc
định teacher lớn luôn đúng hoặc disagreement nghĩa là gold sai.

| Câu hỏi | Đối chứng |
|---|---|
| Context giúp giải tham chiếu hay gây nhiễu? | Comment-only và full context |
| Cấu trúc giúp hơn free rationale? | Cùng nội dung yêu cầu, teacher, ID và budget |
| Kiểm tra rationale có ích? | Free/structured × basic/screened |
| Detector chọn tốt hơn random? | Audit ưu tiên và random; bỏ cùng số rationale |
| Student học được gì? | Gold-only, teacher-label-only, rationale supervision |

Ba tên bước là thiết kế thích ứng của nhóm, không phải kiến trúc đã được chứng
minh. Giải thích quan sát được không chứng minh quá trình suy nghĩ nội bộ.

## Dữ liệu và ranh giới phát triển

Giữ snapshot và manifest hiện tại, không chia lại theo kết quả model. Dùng toàn
bộ hate-only EN/IT/NL của export theo split, không âm thầm quay lại subset
stereotype=yes lịch sử. Đọc counts/support từ `runs/task_c_data_v2/distribution.json`.
Không commit dữ liệu hoặc ví dụ riêng tư trong tài liệu public.

Train dùng tạo guideline, few-shot, supervision và audit. Val dùng chọn cấu hình,
checkpoint. Internal test chỉ báo cáo sau freeze; các mẫu đã dùng để chỉnh prompt
trước đây phải ghi là đã tiếp xúc, không gọi blind test. Official test nằm ngoài
huấn luyện. Sinh rationale cho all không cho phép dùng all cho SFT nội bộ.

Export kiểm tra overlap context/comment chuẩn hóa chính xác giữa split, chưa
loại trừ near-duplicate hoặc cùng video có metadata khác. Nếu có video ID đáng
tin cậy cần kiểm tra thêm. Groups nối các context hoặc comment trùng thành thành
phần liên thông. 3 folds trong train phục vụ OOF scope audit, cân bằng theo
language × scope, không bảo đảm mọi identity. SFT chính dùng seed 42/43/44 trên
cùng split; không nhân mọi cấu hình với cả folds và seeds.

## Teacher và supervision

Chọn một teacher/settings nhất quán; ghi model/version nếu có, effort, interface,
ngày, prompt/input hash, retry và usage khi đo được. Không gọi dữ liệu Codex là
DeepSeek distillation. Không trộn teacher vào cùng condition. CLI không bảo đảm
tái sinh byte-identical; lưu output cố định để tái lập downstream experiments.

Guideline v1 không đổi. Free/structured v2 cùng yêu cầu comment quote, attacked
referent, nguồn context, scope evidence, evidence từng identity và kết luận.
Free là một đoạn; structured là ba trường. Cùng cap 90 whitespace-separated
words; ghi token distribution thực tế vì cùng cap chưa đồng nghĩa cùng compute.
Provider reasoning settings giữ giống nhau; direct quy định output hiển thị,
không chứng minh native reasoning bị tắt.

Sinh label-blind trong workspace chỉ có package. Validator xác minh schema và
quote occurrence, không chứng minh entailment hoặc completeness. Reviewer dùng
`prompts/task_c/review_v2.txt` nhìn candidate nên không phải blind solver. Blind
solver thực sự chỉ xem triplet + guideline trong phiên riêng trước gold/candidate.
Review disagreement không phải chứng nhận annotation sai.

## Bảng P: prompting baseline

| ID | Mode | Input |
|---|---|---|
| P0 | Zero-shot direct | Full triplet |
| P1 | Few-shot direct | Full triplet, 6 train demos cố định seed 42, language × scope |
| P2 | Zero-shot free rationale | Full triplet |
| P3 | Zero-shot structured rationale | Full triplet |

Chạy trên Qwen7B chưa fine-tune và teacher đã chọn. Cùng guideline, ID, parser và
failure policy; P2/P3 cùng evidence budget. Demo selection chỉ đọc train. Lưu
rendered prompt trước inference. Comment-only bỏ context cả query và demos.

Thêm encoder multilingual dự đoán cả scope và identities (ví dụ XLM-R large).
Encoder scope-only cũ chỉ so ở scope. Graph baseline là khảo sát lịch sử; chỉ đưa
vào bảng trực tiếp khi cùng ID, population và metric.

Renderer offline (thay SAMPLE_ID bằng một ID val/test từ manifest):

```powershell
E:
cd E:\qwen_graph_builder
. .\scripts\env.ps1
python -B -m bedrock_bench.task_c_prompt zero_direct SAMPLE_ID --protocol v2
python -B -m bedrock_bench.task_c_prompt few_direct SAMPLE_ID --protocol v2
python -B -m bedrock_bench.task_c_prompt zero_free SAMPLE_ID --protocol v2
python -B -m bedrock_bench.task_c_prompt zero_structured SAMPLE_ID --protocol v2
python -B -m bedrock_bench.task_c_prompt zero_structured SAMPLE_ID --protocol v2 --context comment_only
```

Chỉ render, không gọi API. `--protocol v1` tái tạo format renderer cũ. Runner
`bedrock_bench.v2` thuộc protocol API lịch sử, khác prompt protocol v2 ở đây.

## Bảng S: student và ablation chính

Student cố định Qwen2.5-7B QLoRA. Giữ backbone revision, LoRA targets/rank,
optimizer, label exposure, truncation policy và checkpoint-selection budget.

| ID | Supervision | Vai trò |
|---|---|---|
| S0 | Gold labels | Baseline có giám sát |
| S1 | Teacher labels, không rationale | Hard-label distillation |
| S2 | Gold + free rationale, basic checks | Free baseline |
| S3 | Gold + structured rationale, basic checks | Cấu trúc trước screening |
| S4 | Gold + free rationale, screened | Screening với free |
| S5 | Gold + structured rationale, screened | Hệ thống đầy đủ |

So S2/S3 và S4/S5 để đo cấu trúc; S2/S4 và S3/S5 để đo screening. S1 dùng nhãn
từ structured teacher cố định trước khi xem score, không thay pseudo-label sai
bằng gold. Nếu thiếu prediction, báo coverage và thêm gold-only đối chứng trên
cùng subset để không nhầm tác động label source với số lượng mẫu.

Basic eligibility: hợp lệ schema/quote, đủ hai condition, không có teacher–gold
conflict chưa phân xử. S2/S3 dùng giao tập eligible ID. S4/S5 dùng chung mask
sau screening trên tập đó; loại auxiliary rationale nếu một trong hai condition
không qua review. Báo lý do, số lượng và support bị mất theo condition. Agreement
với gold chỉ tránh supervision mâu thuẫn, không chứng nhận explanation đúng; nó
có thể thiên về mẫu dễ/nhãn phổ biến, phải đo selection bias.

S0/S2–S5 giữ cùng toàn bộ gold train. Mẫu thiếu rationale vẫn học label. Validator
hiện chưa tạo eligibility mask hoặc join gold; cần triển khai bước đó trước SFT.

Multi-task đề xuất: `L_label + lambda * mask_i * L_rationale`. Cùng triplet nhưng
task `predict` xuất JSON labels, task `explain` xuất explanation. Normalize loss
theo token từng task và sample, không để phần dài lấn át label. Mọi student đánh
giá chính bằng `predict`, không cấp teacher rationale làm input inference.

Giữ số label presentations giống nhau; ghi tổng tokens, steps, GPU-hours. Nếu
claim hiệu quả compute, bổ sung gold-only budget tương đương: equal epochs chưa
đủ. Tuning nhỏ trên val (đề xuất LR {5e-5, 1e-4}, lambda {0.25, 0.5}, tối đa
3 epochs); khóa search budget trước, không tune trên test. Pilot GPU quyết định
batch/sequence length. Bảo toàn comment và ghi tỷ lệ context truncation theo ngôn ngữ.

## Audit và ablation bổ sung

Scope detector chỉ ưu tiên scope, không phải detector lỗi identity. Chọn 90 mẫu
ưu tiên (30/ngôn ngữ), 90 random phân tầng ngôn ngữ bằng seed cố định. Cho phép
trùng hai nhóm: review một lần, giữ membership, báo số unique. Hai người đọc độc
lập trước gold/model rồi phân xử. Unresolved khác confirmed error. Ghi agreement,
scope/identity riêng, precision queue và thời gian review. Sampling cân bằng ngôn
ngữ không tự cho tỷ lệ lỗi tự nhiên toàn dataset; thiếu audit toàn bộ thì chưa
ước lượng recall. Không gọi unreviewed samples là human verified.

Đối chứng random: bỏ cùng số rationale theo language × scope; báo chênh lệch
identity cardinality/support, nhất là nhãn hiếm. Dùng selection seeds cố định;
không chọn mask theo test. Nếu muốn claim hơn random cần xem biến động selection,
không chỉ một mask may mắn. Chốt mask trước SFT.

Context ablation train/evaluate S0 và S5 với comment-only/full. Chỉ bỏ context
lúc inference là stress test riêng, không gọi training ablation. Learning curve
25/50/100% là tùy chọn sau các đối chứng chính, lấy subset lồng nhau theo group
và báo support thực tế.

Nếu xóa cả mẫu hoặc sửa gold train: nhánh riêng nguyên bản/audit-based/random
removal, giữ raw gold và review log. Không trộn tác động sửa nhãn với rationale
screening trong bảng S. Không thay gold hoặc bỏ câu khó ở val/test.

## Metric, kết quả và phân tích

Phản hồi BTC cung cấp score dự kiến = 0.5 Scope Macro-F1 + 0.5 Identity Macro-F1
9 nhãn; implementation chưa final trong phản hồi đó. Đối chiếu script chính thức
khi có. Bảng chính dùng fixed-9, không tráo với gold-supported macro hiện có trong
repo. Per-language báo scope macro, identity macro fixed-9, identity micro, exact
match (scope + tập identity không xét thứ tự), invalid rate và composite score.
Language mean là trung bình ba ngôn ngữ; pooled tính lại trên toàn row. Không gọi
pooled accuracy là macro-F1. Missing/invalid vẫn ở mẫu số; per-identity kèm support.

Ba seed báo mean ± sample std, không chỉ best seed. Paired cluster bootstrap theo
video/context cho chênh lệch chính S5–S0, S5–S4, S5–S3; hai model dùng cùng sampled
groups. Báo sampling CI và seed variability riêng, không coi seed × số câu là các
quan sát độc lập. Nếu số group ít, nêu hạn chế CI.

Một `results.csv` tổng hợp, key run_id/split/language, gồm experiment, model,
protocol, seed, status, expected_n, completed_n, scope_macro_f1,
identity_macro_f1_fixed_9, identity_micro_f1, exact_match, invalid_rate, composite,
train_n, rationale_n, prompt_hash, data_hash, config_path, prediction_path,
input_tokens, output_tokens, gpu_hours. Partial run ghi provisional/coverage;
không so với complete. Aggregator toàn ma trận chưa triển khai; không điền điểm
giả vào kế hoạch. Raw prediction vẫn lưu theo run.

Error analysis lấy mẫu cố định từ baseline sai→mới đúng, baseline đúng→mới sai và
cả hai sai. Mã hóa referent, scope generalization, context mention, umbrella,
multi-identity, ngôn ngữ, thiếu data/ambiguity và lỗi kỹ thuật. Phải phân tích lỗi
mới gây ra, không chỉ ví dụ tốt. Diagnostic perturbations cần người xác nhận;
giữ riêng khỏi benchmark gốc.

## Lịch và ưu tiên

Tuần 1: freeze protocol, pilot train, baseline P, teacher audit. Tuần 2: generation,
S0–S5, screening/val. Tuần 3: đủ seed, đối chứng random/context, freeze và báo cáo.
6 conditions × 3 seeds = 18 student runs, chưa tuning/ablation; đo GPU-hours để
giảm nhánh phụ nếu cần. Một Slurm job chạy tuần tự, không hủy job người khác.

Ưu tiên bảng chính, audit, random control. Chưa thêm RL/tree search/pruning/nhiều
teacher. Nếu structured không hơn free, báo đúng và phân tích, không sửa prompt
trên test để đổi kết luận. Bộ bảng báo cáo: data, prompting, student, ablation,
supervision quality, error analysis/cost/limitations.

## Cơ sở tham khảo

- [DUTIR, SemEval 2025 Task 10](https://aclanthology.org/2025.semeval-1.25/): ablation thành phần và phân tích theo ngôn ngữ.
- [PAI, SemEval 2025 Task 11](https://aclanthology.org/2025.semeval-1.150/): thiết kế quanh tính chủ quan và khác biệt giữa mô hình.
- [Edinburgh Clinical NLP, SemEval 2024 Task 2](https://aclanthology.org/2024.semeval-1.265/): prompting, PEFT, consistency/faithfulness ngoài F1.
- [CTYUN-AI, SemEval 2025 Task 1](https://aclanthology.org/2025.semeval-1.3/): báo cả distillation không đạt kỳ vọng.
- [Distilling Step-by-Step](https://aclanthology.org/2023.findings-acl.507/): rationale là auxiliary supervision bằng multi-task; ba trường trong repo là adaptation của nhóm.
