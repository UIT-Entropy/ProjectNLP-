# Guideline Task C — bản làm việc sau phản hồi BTC

## Prompt teacher hiện tại

Dùng `prompts/teacher/deepseek_faq_v1.txt` cho DeepSeek-V3.2. Input chỉ có TITLE, DESCRIPTION, COMMENT; không yêu cầu nhãn implicit/explicit hoặc gold target. Phương án metadata subtype đã bỏ. Prompt chỉ chứa định nghĩa, policy và checklist, không chèn các mẫu test kèm đáp án. Prompt này đã được thử trên val trong run `deepseek_val_faq_v1`; các biến thể thuộc `prompt_survey_v1`. Không trộn với benchmark test cũ. Survey chưa xác nhận prompt mới tốt hơn trên tập đối chứng.

**Audit 29/10/2026:** đọc [GUIDELINE_AUDIT.md](GUIDELINE_AUDIT.md) trước khi coi các quy tắc bên dưới là policy hoàn chỉnh. Các lựa chọn như “principal attack” và ngưỡng mở rộng umbrella vẫn là diễn giải tạm của project. Hai mẫu bị loại chỉ được quarantine, chưa được chứng nhận gold sai; chưa có review ngữ nghĩa độc lập cho toàn train.

Checklist yêu cầu resolve đúng target, kiểm từng identity riêng, kiểm umbrella riêng, đọc đủ các vế/emoji và đối chiếu explanation với JSON để tránh mất mã. Output tối đa ba câu giải thích ngắn rồi JSON ở dòng cuối; thứ tự mã không có ý nghĩa. Đây là hướng dẫn cần đánh giá trên val, không bảo đảm teacher đạt ngưỡng Exact Match nào.

Đây là policy của project, không phải guideline annotation chính thức. Nguồn xác nhận: phản hồi BTC người dùng cung cấp ngày 28/10/2026, các mục 1.1–1.9 và 3.1–3.3. Ví dụ thực nghiệm bên dưới chỉ lấy từ các file `*_train.tsv` hiện tại. Không dùng các ca test đã phân tích để chọn mẫu loại.

## Những kết luận phải cập nhật từ phản hồi BTC

- Annotator chỉ xem title, description, comment; giả thuyết trước đây rằng họ xem video/thumbnail không còn phù hợp.
- Identity là mọi identity được nhận thấy như đối tượng có thể bị công kích, không chỉ căn tính thực được xác nhận của nhân vật.
- `q` gồm **queer và questioning**.
- Umbrella đi kèm mã cụ thể khi định kiến hàm ý rộng hơn identity đó. BTC nêu ví dụ định kiến truyền xu hướng tính dục cho con. Vì thế câu hỏi baby/gay trong báo cáo cũ không còn là bằng chứng tốt để nghi gold sai.
- Phủ nhận mọi giới ngoài nam/nữ có thể nhắm `t,i,nb` theo chính sách BTC. Không tự gán mọi comment có từ male/female: cần lời phủ nhận, không phải trích dẫn/phản bác.
- Khi công kích một người nhưng lên án rộng lối sống/nhóm, có thể chọn group và umbrella.
- Gay dùng cho phụ nữ có thể được gán l hoặc l,g tùy cách hiểu. Điều này không cho phép tự thêm g cho mọi lesbian hoặc l cho mọi gay.
- BTC cho phép sửa training; bản data chính thức chưa sửa lại trong cuộc thi. Việc cho phép sửa không biến mọi bất đồng thành lỗi gold.

## Quy trình annotation của project

1. Đọc cả triplet, phân biệt lời của commenter với trích dẫn, phủ định, mỉa mai và phản bác.
2. Ghi ngắn đối tượng công kích; với mỗi identity chọn, chỉ ra span hoặc hàm ý của định kiến. Không yêu cầu căn tính thực của người đó phải được chứng minh nếu lời công kích gán căn tính ấy.
3. Scope individual khi công kích cá nhân/nhân vật nhận diện được. Scope group khi lời phát biểu khái quát về nhóm hoặc phủ nhận/lên án căn tính/lối sống nói chung, dù xuất phát từ người trong video. Một tập người cụ thể và một nhóm xã hội có thể mơ hồ: không quyết định chỉ bằng số nhiều; nếu không phân xử được thì đưa review, không đoán chắc.
4. Chọn toàn bộ identity có căn cứ bị nhắm; không chọn chỉ vì được nhắc, trích dẫn hoặc vì nằm trong tên tác phẩm/tổ chức.
5. Xét riêng umbrella: định kiến có mở rộng tới cộng đồng không? Giữ mã cụ thể bên cạnh umbrella khi chúng cũng là đối tượng công kích. Không thay tất cả mã cụ thể bằng umbrella và không tự thêm umbrella cho mọi mẫu.
6. Kiểm tra lại từng mã đã chọn và các mã dễ bỏ sót; chú ý emoji, các vế nối, ngôn ngữ gián tiếp. Không dùng lời giải thích trôi chảy thay cho kiểm tra đủ tập nhãn.
7. Nếu còn hai cách hiểu hợp lý không thể phân xử bằng triplet/policy, đánh dấu ambiguous để adjudicate hoặc loại khỏi train-clean; không tuyên bố đó là gold sai.

## Chín mã

| Mã | Ý nghĩa và ranh giới |
|---|---|
| l | Lesbian. Không suy ra chỉ vì một phụ nữ bị nhắc trong quan hệ cùng giới; cân nhắc căn tính mà lời công kích gán. |
| g | Gay. Gay nữ có thể l hoặc l,g theo cách đọc; không có ánh xạ giới tính → mã tuyệt đối. |
| b | Bisexual. Đối tác hiện tại không tự xóa căn tính bisexual. |
| t | Transgender; cả công kích căn tính bị gán và phủ nhận trans theo định kiến. |
| q | Queer/questioning. Tên phim Queer không tự xác nhận identity người tham gia phim. |
| i | Intersex. Không đồng nghĩa t, nhưng có thể cùng bị nhắm bởi một phát biểu phủ nhận nhị nguyên theo BTC. |
| a | Asexual; không mặc định đồng nghĩa độc thân, độc thân tu hành hoặc ally. |
| nb | Non-binary; không mặc định suy ra t trong mọi trường hợp, nhưng có thể cùng t/i khi nội dung phủ nhận nhắm tất cả. |
| lgbtqia+ | Cộng đồng nói chung hoặc định kiến mở rộng ngoài identity cụ thể. Là một mã nguyên khối. |

## Không chấm thứ tự multi-identity

`group_g,l` và `group_l,g` giống hệt nhau. `g,lgbtqia+` là hai mã, không phải g lặp lại. `nb` và `lgbtqia+` không bị tách chữ. Thứ tự chuẩn chỉ để serialize/diff, không phải yêu cầu model phải làm đúng mới được điểm. Khi đọc/chấm dùng tập mã hoặc vector 9 chiều. Mã lạ vẫn bị từ chối.

`baseline.metrics.parse_target` đã dùng frozenset từ trước; không cần đổi điểm các run cũ. Các chuỗi có ký hiệu gộp như lg nên normalize trước khi đưa vào metric; parser model trong teacher_benchmark đã hỗ trợ việc này. Không sửa parser/prompt của run đã frozen.

## Ví dụ TRAIN đã đọc và quyết định

| ID | Quan sát | Quyết định |
|---|---|---|
| training_EN_0285 | Video intersex, commenter chế giễu bằng InterCaucaisan; gold group_i. | Giữ. Identity có thể bị ám chỉ qua cách nhại, không cần nhắc đúng mã. |
| training_EN_1746 | Video xác nhận intersex; “So she is a freak and needs psychiatric help.”; gold individual_i. | Giữ. Xúc phạm người cụ thể, identity được resolve bằng context. |
| training_NL_2038 | “Je word gewoon als man of vrouw geboren en dat is het ...”; gold group_t,i,nb. | Giữ. Phù hợp FAQ 1.7 về phủ nhận ngoài nhị nguyên. |
| training_NL_0041 | “god created only two genders ! ...”; gold group_nb. | Loại khỏi train-clean để chờ phân xử: lệch cách vận dụng binary-denial trong policy này. Không kết luận gold sai. |
| training_EN_1687 | Tên phim Queer, comment chê người Daniel Craig ngồi cùng; gold individual_q. | Loại tạm vì evidence identity mơ hồ. Không suy q chỉ từ tên phim. |
| training_NL_1713 / training_NL_1485 | Cùng context squatters t/nb, các comment kêu bạo lực khác nhau có scope khác. | Chưa coi là lỗi tự động: context giống nhưng comment không giống; cần review scope riêng. |

## Build train-clean có audit

Chạy từ root repo trên PowerShell:

```powershell
E:
cd E:\qwen_graph_builder
python -B -m data_curation.build
```

Output `data_curation/outputs/train_v1/`:

- `train.jsonl`: tất cả hate-only TRAIN được giữ, có scope, identities, target chuẩn hóa và target_original.
- `train_stereotype_yes.jsonl`: subset stereotype=yes cho đối chiếu thiết lập cũ. Không âm thầm thu hẹp toàn bộ Task C vào subset này.
- `excluded.json`: toàn bộ triplet, gold gốc, lý do loại và quyết định review.
- `manifest.json`: hash source/decisions, số lượng và trạng thái review.

Không sửa TSV gốc; không động val/test hoặc prediction cũ. Bản này là dataset đầu vào mới, chưa được nối vào các trainer cũ. Khi chạy thí nghiệm mới, trainer cần đọc JSONL/field tương ứng hoặc adapter rõ ràng; không trỏ loader TSV cũ vào thư mục này rồi giả định nó đã lọc.

Tự động chỉ phát hiện lỗi schema, thiếu comment, target mâu thuẫn trên cùng triplet (so theo tập nhãn). Không loại nhãn hiếm, đa nhãn, câu khó hoặc câu teacher sai. Các loại trừ ngữ nghĩa được ghi trong decisions.json. Toàn bộ TRAIN được audit cấu trúc; review ngữ nghĩa mới là chọn lọc, chưa phải chứng nhận toàn bộ dữ liệu sạch. Khi thêm quyết định, kiểm tra tác động phân bố nhãn/ngôn ngữ trước khi train.

## Metric và thí nghiệm sau này

Theo phản hồi BTC, score Task C dự kiến là trung bình Scope Macro-F1 và Identity Macro-F1 9 nhãn, mỗi phần 50%; xếp hạng riêng từng ngôn ngữ. BTC nói implementation chưa final. Exact Match là metric phụ của project, không được gọi là official primary score. Giữ gold val/test nguyên bản để so sánh; nếu có bản adjudicated thì báo riêng.

Prompt cũ và báo cáo phân tích cũ là lịch sử trước FAQ. Đặc biệt cần đọc lại các nhận định umbrella, binary-denial, q và missing-video theo các xác nhận trên. Không rerun API hoặc đổi nhãn benchmark tự động khi build train-clean.
# Task C data export

Run `python -B -m data_curation.task_c_data` from the repository root to export the internal split and grouped folds from `data/raw_data/`. See the [data layout](../data/raw_data/README.md) and [reasoning generation plan](../data/reasoning_data/plan.md).

The sections below document historical runs. The optional curated view needs the team's local `decisions.json`. Organizer correspondence and sample-level audit notes are stored locally.

