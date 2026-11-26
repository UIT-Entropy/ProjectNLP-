# Guide GPU cho context baseline và cả hai baseline

Dùng [guide chung EN / IT / NL](../../docs/README_HPC_RUN_GUIDE.md) để đồng bộ code, reuse cache và chạy đủ hai baseline bằng Slurm.

Đầu tiên mở **PowerShell trên máy cá nhân**, chuyển vào ổ E và thư mục project:

```powershell
cd "E:\qwen_graph_builder"
```

Sau đó làm bước đồng bộ `scp` và đăng nhập `ssh` trong guide chung ở trên. Khi đã vào HPC, chạy các lệnh Bash sau trong phiên SSH:

```bash
cd /datastore/$USER/projects/qwen_graph_builder
mkdir -p logs
RUN_TAG=review_v2 bash scripts/submit_baselines.sh
```

Chỉ chạy context baseline trên ba ngôn ngữ:

```bash
RUN_TAG=context_review_v2 bash scripts/submit_baselines.sh --array=3-5%1
```

Chọn lệnh chạy cả hai baseline hoặc lệnh chỉ chạy context, không chạy cả hai. Output riêng ở `baseline_context/outputs/<language>/<RUN_TAG>/`. Cả graph builder và reasoning dùng Qwen2.5-14B đã cache; không chạy inference trên login node. Guide chung có preflight pin data v8, chặn submit trùng, bảng array indices, logs, smoke và resume. Context baseline mặc định tính graph lỗi là lỗi; raw fallback là lựa chọn riêng.
