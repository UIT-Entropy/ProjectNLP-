# Multilingual scope ensemble: individual / group

Before running commands, load the source path from the repository root: `. .\scripts\env.ps1` (PowerShell) or `source scripts/env.sh` (Bash). See the [module map](../README.md).

Fine-tune ba encoder đa ngôn ngữ, mỗi encoder học trực tiếp phân loại scope từ văn bản gốc:

| Tên trong code | Checkpoint | Họ kiến trúc |
|---|---|---|
| deberta | microsoft/mdeberta-v3-base | DeBERTa-v2/v3 đa ngôn ngữ |
| roberta | FacebookAI/xlm-roberta-base | XLM-RoBERTa |
| modernbert | jhu-clsp/mmBERT-base | ModernBERT đa ngôn ngữ |

Revision của cả ba được pin trong config.json. Dùng head sequence classification hai lớp; không sinh JSON bằng LLM, không xây graph. Nhãn cố định `0=individual`, `1=group`. Các model card: [mDeBERTa](https://huggingface.co/microsoft/mdeberta-v3-base), [XLM-R](https://huggingface.co/FacebookAI/xlm-roberta-base), [mmBERT](https://huggingface.co/jhu-clsp/mmBERT-base).

Chỉ dùng stereotype=yes, hate đã biết, từ cả EN/IT/NL train/val/test trong archive. Không trộn test vào train hoặc tối ưu vote. Code kiểm tra ID trùng và context/comment chuẩn hóa trùng qua split trong mỗi ngôn ngữ. Đầu vào model chỉ có comment/title/description; gold và ID không được tokenize.

Comment đứng trước, có marker riêng cho ba field. Title tối đa 64 token, description tối đa 96 token. Comment dài chia cửa sổ có overlap, không bỏ đuôi; mỗi cửa sổ đọc cùng context. Loss mỗi cửa sổ nhân nghịch đảo số cửa sổ của mẫu; khi dự đoán, lấy trung bình xác suất các cửa sổ về một comment. Các tỷ lệ chia cửa sổ/cắt context lưu ở tokenization.json. Đây là classifier chuẩn của từng backbone, không phải architecture hai nhánh pooling đã bàn trước đó.

Train mặc định 5 epoch, early stopping patience=2, batch=4, accumulation=4, AdamW lr=2e-5, decay=.01, warmup=10%, weighted cross-entropy lấy trọng số từ train, gradient checkpointing và AMP BF16 khi GPU hỗ trợ. Mỗi model chọn checkpoint bằng **trung bình Macro-F1 của ba ngôn ngữ trên validation** tại threshold=.5. Một seed=42; chưa đánh giá độ biến thiên nhiều seed.

Ensemble tối ưu **soft vote** trên validation: trọng số không âm tổng bằng 1, grid bước .1 (66 bộ, cho phép trọng số 0), ngưỡng group .30–.70 bước .05 (9 ngưỡng); tổng 594 ứng viên. Objective là trung bình Macro-F1 ba ngôn ngữ. Khi bằng điểm ưu tiên pooled F1, ngưỡng gần .5 rồi trọng số cân bằng hơn. Lựa chọn được lưu trước khi đọc dự đoán test để chấm. Báo cả ba model đơn lẻ, hard majority vote, equal soft vote và optimized soft vote. Trọng số 0 nghĩa validation chọn bỏ một model; không ép ensemble phải thắng từng model.

Đây là kết quả **scope-only supervised**, không so trực tiếp điểm này với full-target exact match của baseline zero-shot. Mốc .90 là mục tiêu thực nghiệm, không được bảo đảm. Cả chọn checkpoint và chọn vote đều dùng validation nên validation có độ lạc quan sau tối ưu; test chưa dùng tối ưu, dù đã được quan sát trong phân tích baseline. Không điều chỉnh hyperparameter theo test.

## Chạy trên GPU HPC

Ở PowerShell máy cá nhân:

```powershell
E:
cd E:\qwen_graph_builder
ssh -i "$env:USERPROFILE\.ssh\id_ed25519" phuocnth@hpc.uit.edu.vn
```

Sau khi đã SSH vào HPC, terminal là Bash/Linux:

```bash
cd /datastore/$USER/projects/qwen_graph_builder
source /datastore/$USER/venv/bin/activate
export HF_HOME="/datastore/$USER/models/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
export PYTHONPATH="$PWD/.scope_deps${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p logs
RUN_TAG=scope_v1 bash scripts/submit_scope_ensemble.sh
```

**Chạy `bash scripts/submit_scope_ensemble.sh`**, wrapper sẽ chuẩn bị manifest và gọi sbatch đúng một lần. Không chạy wrapper bằng sbatch. Đợi `[submitted] RUN_TAG=scope_v1 JOB_ID=...`; nếu terminal im lặng, kiểm tra queue trước khi thử lại. Tên run đã tồn tại sẽ bị chặn. Một job GPU chạy ba model tuần tự và chấm ensemble, không cần ba GPU. Không có lệnh hủy job trong pipeline.

Cache chưa có thì tokenizer/model được tải vào chính HF_HUB_CACHE ở datastore. Không cần tải trước bằng máy cá nhân. Không cài lại requirements cũ, không tạo lại venv. Hai dependency mới có file requirements-extra.txt và dùng thư mục project-local .scope_deps, không thay package trong venv chung:

```bash
python -m pip install --no-deps --target "$PWD/.scope_deps" -r src/scope_ensemble/requirements-extra.txt
```

Nếu bước triển khai đã cài và import thành công, bỏ qua lệnh pip này. Job có thể cần internet khi tải checkpoint lần đầu.

Theo dõi:

```bash
job_id=$(cat runs/scope_ensemble/scope_v1/job_id.txt)
job_id="${job_id%%;*}"
squeue -j "$job_id"
tail -f "logs/scope_ensemble_${job_id}.out"
# Ctrl+C chỉ dừng xem log.
tail -f "logs/scope_ensemble_${job_id}.err"
sacct -j "$job_id" --format=JobID,State,ExitCode,Elapsed
```

Job giới hạn 4 giờ; tốc độ thực tế chưa đo. Nếu TIMEOUT/FAILED, kiểm tra log trước. Khi chắc job cũ đã dừng, tiếp tục cùng run:

```bash
cd /datastore/$USER/projects/qwen_graph_builder
RUN_TAG=scope_v1 sbatch scripts/run_scope_ensemble.sh
```

Resume không chạy wrapper prepare lần nữa. Model đã hoàn tất được bỏ qua sau kiểm tra hash; model đang train tiếp từ checkpoint cuối epoch, epoch dở sẽ chạy lại. File .write.lock chặn hai job ghi cùng run. File job_id.txt là ID lần submit đầu; sau resume dùng ID mới sbatch trả về để xem log. Không thay code/config/data của run đang chạy; verifier sẽ từ chối. Muốn thí nghiệm mới dùng RUN_TAG mới và config mới.

## Output và kiểm tra

Tất cả ở `runs/scope_ensemble/scope_v1/`:

- manifest.json, config.json, train/val/test.jsonl: dữ liệu đã chọn, checksum source/data/config và phân bố nhãn.
- deberta/, roberta/, modernbert/: best/ (model + tokenizer), last.pt (model/optimizer/scheduler/scaler/RNG), history.json, best_validation.json, tokenization.json, val_predictions.jsonl, test_predictions.jsonl, metrics.json, completed.json.
- ensemble/selection.json: weights, threshold, mục tiêu và điểm validation.
- ensemble/metrics.json: điểm scope từng model và từng cách vote, pooled và theo ngôn ngữ; F1 từng lớp và confusion matrix gold-rows.
- ensemble/test_predictions.jsonl và .csv: nhãn individual/group, xác suất và dự đoán từng model.

Model best/ tải được bằng AutoModelForSequenceClassification. Comment windowing và context budget phải giữ đúng khi inference dữ liệu mới. Checkpoint last.pt chỉ nên nạp từ run do mình tạo, không từ nguồn không tin cậy.

Kiểm tra CPU không tải weights:

```powershell
python -B -m unittest discover -s src/scope_ensemble/tests -v
```

Unit test dùng tokenizer giả và xác suất giả để kiểm tra logic; không chứng minh model đạt điểm tốt hay GPU training đã chạy thành công.
