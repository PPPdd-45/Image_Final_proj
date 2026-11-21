# Evaluation: ทำผลซ้ำ

ทุกคำสั่งรันจากโฟลเดอร์ราก (root) ของ repo ผลจะเขียนลง `results/` — ไฟล์ cache (`*.npz`, `*.npy`, ภาพ crop)
ถูก `.gitignore` ไว้ ส่วน `report.md` / `results.json` / `*.png` อยู่ใน git

| สคริปต์ | ทำอะไร |
|---|---|
| `extract_syntfer.py` | ภาพนิ่ง → MediaPipe (โหมด IMAGE) → 52 blendshapes + 45 THA4 pose → `results/syntfer_features.npz` |
| `extract_ravdess.py` | วิดีโอ → MediaPipe (โหมด VIDEO, 15 fps) → blendshapes, THA4 pose, ภาพหน้า crop → `results/ravdess/` |
| `evaluate.py` | SyntFER: THA4 rules, logistic regression, MLP บน blendshapes / THA4 pose |
| `evaluate_facs.py` | SyntFER: FACS prototype + cosine (Aldenhoven et al., *Sensors* 2026) เทียบกับ MLP, 6 และ 7 คลาส |
| `evaluate_hsemotion.py` | SyntFER: โมเดลภาพหน้า zero-shot ทุกตัวใน `models/` + ตารางรวม `results/comparison.md` |
| `evaluate_ravdess.py` | RAVDESS: ทุกวิธี ระดับคลิป/เฟรม, EMA, การกระพริบของป้าย, 95% CI แบบ bootstrap ข้ามนักแสดง, ablation ขนาด crop |
| `per_class_report.py` | precision/recall/F1 ราย class ของโมเดลที่เลือก (จาก cache, ไม่รันโมเดล) |
| `evaluate_fer2025_sample.py` | FER2025 แบบสุ่มตัวอย่าง (HTTP Range) แยกภาพขาวดำ/สี |
| `download_models.py` | ดาวน์โหลด HSEmotion อีก 5 ตัวที่ใช้เทียบ |
| `export_torch_fer.py` + `safe_pickle.py` | แปลง POSTER V2 / DDAMFN++ (PyTorch) เป็น ONNX โดยโหลด checkpoint แบบจำกัด class (กัน pickle รันโค้ด) |

## ลำดับการรัน

```powershell
pip install -r requirements.txt

# 0) ข้อมูล (ดู datasets/README.md) และโมเดลเปรียบเทียบ
powershell -ExecutionPolicy Bypass -File datasets\download_syntfer.ps1
powershell -ExecutionPolicy Bypass -File datasets\download_ravdess.ps1
python evaluation\download_models.py

# 1) SyntFER (MediaPipe ~28 ms/ภาพ, ใช้ทุก core: ~15 นาที)
python evaluation\extract_syntfer.py datasets\SyntFER\images results\syntfer_features.npz
python evaluation\evaluate.py results\syntfer_features.npz --cross-subset
python evaluation\evaluate_facs.py results\syntfer_features.npz
python evaluation\evaluate_hsemotion.py results\syntfer_features.npz datasets\SyntFER\images

# 2) RAVDESS (~7 นาที extract, ~30 นาที evaluate ทุกโมเดล)
python evaluation\extract_ravdess.py datasets\RAVDESS results\ravdess
python evaluation\evaluate_ravdess.py
python evaluation\per_class_report.py

# 3) FER2025 แบบสุ่ม (ดาวน์โหลด ~280 MB)
python evaluation\evaluate_fer2025_sample.py
```

`evaluate_hsemotion.py` และ `evaluate_ravdess.py` ใช้เฉพาะโมเดลที่มีไฟล์ใน `models/` — ถ้าไม่ได้ดาวน์โหลด/แปลง
ตัวเปรียบเทียบ ตารางที่ได้จะมีแค่ `enet_b0_8_va_mtl` (ถ้ามี cache `logits_*.npy` อยู่แล้ว จะไม่รันโมเดลซ้ำ)

## POSTER V2 และ DDAMFN++ (ไม่บังคับ)

ต้องใช้ torch (`pip install -r requirements-export.txt`) — บน Windows ที่เปิด Smart App Control, DLL ของ torch
จะถูกบล็อก ต้องแปลงบนเครื่องอื่นหรือปิด SAC

```powershell
git clone --depth 1 https://github.com/Talented-Q/POSTER_V2.git third_party\fer_repos\POSTER_V2
git clone --depth 1 https://github.com/SainingZhang/DDAMFN.git  third_party\fer_repos\DDAMFN
# POSTER V2 weights (Google Drive, จาก README ของ repo): ir50, mobilefacenet, AffectNet-7 checkpoint
python -m gdown 17QAIPlpZUwkQzOTNiu-gUFLTqAxS-qHt -O third_party\fer_repos\POSTER_V2\models\pretrain\ir50.pth
python -m gdown 1SMYP5NDkmDE3eLlciN7Z4px-bvFEuHEX -O third_party\fer_repos\POSTER_V2\models\pretrain\mobilefacenet_model_best.pth.tar
python -m gdown 1c_gp5UdlcMjIB2dZtdhXFfHOQg1OqU-D -O third_party\fer_repos\POSTER_V2\checkpoint\affectnet7.pth
python evaluation\export_torch_fer.py     # -> models\posterv2_affectnet7.onnx, models\ddamfnpp_affectnet7.onnx
```

สิ่งที่สคริปต์แก้เพื่อให้แปลงได้ (ผลลัพธ์เท่ากับ PyTorch: ตรวจที่ batch 1, 4, 13):
- POSTER V2: `window_reverse` คำนวณ batch ด้วย `int()` ซึ่งถูก trace เป็นค่าคงที่ → ใช้ `-1` แทน
- DDAMFN++: `AdaptiveAvgPool2d((None, 1))` แปลงเป็น ONNX ไม่ได้ → ใช้ `mean(dim, keepdim=True)` (เท่ากันทางคณิตศาสตร์)
- checkpoint จาก Google Drive โหลดผ่าน `safe_pickle.torch_load` (torch 1.13 ไม่สนใจ `pickle_module=` ถ้าไม่ได้ตั้ง
  `weights_only` จึงเรียก loader ภายในของ torch ตรง ๆ)
