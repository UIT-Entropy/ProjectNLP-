# Review logic, prompt và cách chạy — 15/10/2026

Kết luận: hai pipeline có thể dùng làm baseline thăm dò. Code hiện đã có kiểm tra vận hành để tránh chạy sai data, ghi trùng output và reuse kết quả không tương thích. **Chưa có bằng chứng inference trên GPU cho bản đã sửa**, nên không cam kết mọi mẫu sẽ có graph/nhãn hợp lệ hoặc điểm sẽ tốt. Job tự chạy smoke kỹ thuật trước lượt đầy đủ, cùng một model đã load.

## Những lỗi và rủi ro đã xử lý

| Vấn đề trước review | Hậu quả | Thay đổi |
|---|---|---|
| Chỉ kiểm tra tên TSV | File EN cũ 110 dòng vẫn chạy như v8 | Pin SHA-256 và số mẫu của ba test trong code; preflight trước submit và trước load model |
| Submit liên tiếp, output chung | Nhiều job trộn record | Wrapper lưu job ID/marker theo RUN_TAG; flock chặn hai writer cùng thư mục |
| Resume baseline chỉ theo ID | Dùng lại graph/prediction của text hoặc config khác | Kiểm tra model/config/prompt hash/input hash; prediction gắn với graph artifact |
| Lần ghi JSONL bị đứt do hủy job | Không resume được | Chỉ phục hồi dòng cuối chưa kết thúc newline, backup phần đứt; không bỏ qua JSON lỗi giữa file |
| Hai lần load model cho hai bước | Tốn startup và khó theo dõi | Pipeline một process và model session dùng chung cho smoke, graph và reasoning |
| device_map auto | Có thể offload ngoài ý muốn | Chọn GPU logic 0 được Slurm cấp; báo lỗi nếu weights nằm CPU/disk |
| Tokenize sau chat template dùng default special tokens | Có thể thêm special tokens hai lần | add_special_tokens=False theo tài liệu Transformers |
| stdout bị buffer | Tưởng job không chạy và submit lại | PYTHONUNBUFFERED, START/END stage và log loaded/reusing model |
| Context prompt cấm mọi array rỗng | Mâu thuẫn với participants=[] và alias_edges=[] | Viết lại quy tắc rỗng theo từng trường; giữ object-only graph có grounding |
| Mặc định raw fallback trong điểm chính | Điểm có thể đến từ raw text khi graph hỏng | Default error, lỗi nằm trong mẫu số; fallback là lựa chọn riêng có cờ và số đếm |
| RNG phụ thuộc thứ tự/resume | Sample còn lại có output khác chỉ vì đã skip ID trước | Seed theo seed gốc + sample/video key + attempt |

Cache vẫn pin bằng Slurm vào `/datastore/$USER/models/huggingface/hub`. File thiếu được tải vào đó; không tải model 4B. Graph budget của bộ chạy mới là 4096 cho cả hai nhánh, reasoning 512; standalone graph CLI vẫn có default cũ 2048 nếu tự gọi trực tiếp. So sánh thí nghiệm nên dùng cùng bộ chạy và manifest, không trộn hai cấu hình.

## Hai ý tưởng đang thực sự được so sánh

| | baseline | baseline_context |
|---|---|---|
| Extraction input | Title + description + comment | Title + description |
| Graph | Entity nodes, binary relation edges | Objects, atomic facts, participant roles, spans |
| Số graph EN/IT/NL | 107 / 119 / 170 | 20 / 14 / 18, dùng chung theo context trùng chính xác |
| Classification input | Graph | Graph + comment nguyên văn |
| Comment graph | Có thông tin comment được trích thành cạnh | Không có; comment chỉ là input của classifier |
| Target schema | Cùng định nghĩa/grammar nhãn | Cùng định nghĩa/grammar nhãn |

Ưu điểm hợp lý của nhánh context: giữ nguyên cách nói, dấu phủ định, đại từ và sắc thái trong comment; dùng chung cùng một video graph cho các comment cùng context, giảm số lần extraction. Tách nguồn cũng giúp không nhầm lời commenter thành sự kiện trong video.

Tuy nhiên, **graph vẫn là bước nén thông tin**. Giữ comment nguyên văn không bảo đảm title/description được bảo toàn. Hai nhánh còn khác cả representation và quyền truy cập raw comment; nếu điểm khác nhau, chưa thể kết luận chỉ do tách comment hoặc topology tốt hơn. Một kiểm soát mạnh hơn cho nghiên cứu tiếp là giữ cùng schema và chỉ thay đổi chỗ đặt comment, hoặc thêm direct-text baseline; chưa triển khai vì phạm vi đã chốt chỉ gồm hai nhánh hiện tại.

Classifier hiện đọc graph được serialize thành JSON. Chưa có retrieval, graph traversal, logical proof hoặc kiểm chứng kết luận bằng thuật toán trên cạnh. Vì vậy gọi đây là LLM classification có graph context là chính xác hơn việc tuyên bố đã đo được lợi ích riêng của graph reasoning.

## Prompt và validator bảo đảm đến đâu?

Prompt thường giữ schema đơn giản, không có nhãn gold hay quy tắc extraction riêng nhắm target. Đổi lại, unary claim được biểu diễn qua node thuộc tính và cạnh; nguồn trích dẫn, phủ định, điều kiện có thể bị rút gọn. Validator chỉ kiểm tra structure/field/ID, **không chứng minh quan hệ đúng**.

Prompt context yêu cầu giữ attribution, quotation, negation, uncertainty; chỉ merge object khi identity rõ ràng. Exact spans kiểm tra bằng Python, offsets sai có thể sửa nếu substring duy nhất; trường hợp lặp mà offsets không xác định thì báo lỗi. Có thể không có participant; không ép tạo người/nhóm để nối graph. Có thể có graph chỉ gồm grounded objects nếu chưa có atomic claim an toàn. Không có object hoặc fact nào trên input có nội dung vẫn là lỗi.

Ví dụ tự tạo, không phải kết quả mô hình:

```text
DESCRIPTION: The mayor claims that the policy failed.
```

Fact phải giữ ý “mayor claims policy failed”. Nếu model ghi “policy failed” như sự thật thì evidence span vẫn có thể khớp nguyên văn nhưng semantic interpretation đã sai. Python không phát hiện được lỗi đó chỉ bằng substring. Tương tự, participant trỏ đúng ID có tồn tại vẫn có thể gán nhầm vai agent/recipient.

Ví dụ khác: title/description giới thiệu Alice, nhưng comment nói về một nhóm nói chung. Classifier không được lấy Alice làm individual target chỉ vì Alice là node nổi bật. Prompt có giải thích khác biệt scope; không có validator nào chứng minh quyết định scope đúng gold mà không giải lại bài toán.

Một video graph sai có thể ảnh hưởng nhiều comment dùng chung. Cần audit graph/fact theo context và lỗi target theo comment, không xem các lỗi đó là độc lập. Quá trình extraction hiện chưa có auto chunking: gửi full source, không truncate; quá context window thì failed. Coverage flag mô tả input gửi đi, không đo đầy đủ claim extraction.

## Nhãn và phạm vi evaluation

Đã đối chiếu scope `individual/group`, thứ tự identity codes, umbrella `lgbtqia+` và điều kiện `none` với [README chính thức StereoQueerEval](https://github.com/StereoQueerEval/StereoQueerEval_SemEval-2027). Hai classifier dùng một file `src/baseline/labels.py`, không cắt chuỗi prompt của nhau. Vocabulary sinh từ schema, không lấy danh sách nhãn xuất hiện trong gold test.

`none` chỉ phù hợp với comment không hateful trong bài toán gốc. Các subset hiện tại đã được kiểm tra hate-only, nên cấm none là nhất quán. Điều này không phải mô hình phát hiện hate hoàn chỉnh: đã biết hate và đã lọc stereotype=yes trước inference. Không được báo điểm target trên subset này như điểm trên toàn bộ dữ liệu gốc.

Điểm full subset luôn tính cả lỗi/thiếu; exact match so scope và tập identity, không phụ thuộc thứ tự mã. Cần đọc cùng identity F1, scope F1, graph coverage, prediction coverage và fallback count. Test là split nội bộ; các phân tích cũ đã đọc một phần dữ liệu, không coi đây là test chưa từng được quan sát.

## Bằng chứng kiểm tra và phần còn lại

Đã thêm unit/integration tests cho: chọn đúng ngôn ngữ, pin data cũ, seed/resume, changed text/config, latest-success dedup, torn JSONL tail, spans/offsets/participant IDs, model-session reuse, chat template tokenization, smoke gate không nhìn correctness, và pipeline order. Shell integration dùng fake sbatch/python/nvidia-smi để kiểm tra đúng 6 route, chặn submit trùng và chặn writer đồng thời; không submit thật lên HPC.

Kết quả kiểm tra local cuối lượt review: **23 Python tests pass** (17 baseline/shared và 6 context); shell integration pass; các Bash scripts qua `bash -n`. Tóm tắt Python ở `logs/review_local/python_test_results.json`; các log debug dài đã được dọn. Model và CUDA generation trong tests được giả lập, không phải điểm inference GPU.

Cần xem kết quả GPU smoke thực tế và audit thủ công khoảng 30–50 context/fact instances nếu khả thi, có phủ cả ba ngôn ngữ. Không đổi prompt theo nhãn test để tối ưu điểm rồi báo đó là đánh giá chưa qua tuning.

Tài liệu kỹ thuật đã đối chiếu: [Transformers chat templates](https://huggingface.co/docs/transformers/v4.52.3/chat_templating), [bitsandbytes quantization](https://huggingface.co/docs/transformers/quantization/bitsandbytes). Cách chạy cụ thể: [guide GPU](README_HPC_RUN_GUIDE.md).
