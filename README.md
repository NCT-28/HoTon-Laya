# HoTon-Laya

Thử Laya (`convaiinnovations/laya-multilingual`) làm bộ đoán tool cho HoTon Agent. Kết quả đo và lý do chuyển sang e5:
`HoTon-LmR/docs/superpowers/specs/2026-12-02-laya-group-router-shadow-design.md` (§3, §5.1).

## Script (`scripts/`)

| File | Việc |
|---|---|
| `laya_ask.py` | Hỏi `laya-serve` 100 câu theo 4 nhóm |
| `laya_finetune.py` | Fine-tune 4 nhóm, ghi `laya_out/ckpt` |
| `laya_tool_finetune.py` | Fine-tune 28 tool, ghi `laya_out/ckpt-tools` |
| `laya_tool_eval.py` | Đánh giá model 28 tool qua `laya-serve` |
| `laya_gpu_tune.py` | Unload model của gateway, train trên GPU, load lại. Chat ngừng trong lúc chạy |
| `laya_tools.py`, `laya_*data*.py`, `laya_tool_test*.py` | Danh sách tool, câu train, câu test |

Các file dữ liệu ở hàng cuối, `laya_ask.py` và `laya_tool_eval.py` có **bản sao** trong `HoTon-LMGateway/scripts/`, vì bộ
gợi ý e5 ở đó dùng chúng. Sửa dữ liệu ở một nơi không đổi nơi kia.

## Chạy

Cần Python đã cài `laya` (đã dùng 0.5.10) và torch. `laya_out/` không đưa vào git.

```bash
python -B scripts/laya_tool_finetune.py                 # LAYA_TRAIN_DEVICE=cpu để ép CPU
LAYA_URL=http://127.0.0.1:8765 LAYA_MODEL=laya-tools python -B scripts/laya_tool_eval.py

# GPU: cần GATEWAY_API_KEY trong môi trường
LAYA_PYTHON=/path/to/venv/bin/python python3 -B scripts/laya_gpu_tune.py
```
