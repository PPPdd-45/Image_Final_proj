# THA4 Emotion Recognition

ระบบแยกอารมณ์จากสีหน้าแบบ real-time จากเว็บแคม เพื่อใช้ขับ avatar ของ
[Talking Head(?) Anime 4 (THA4)](https://github.com/pkhungurn/talking-head-anime-4-demo)
ใช้ MediaPipe ตัวเดียวกับที่ THA4 ใช้ขยับ avatar แล้วต่อโมเดลแยกอารมณ์จากภาพหน้า
(HSEmotion `enet_b0_8_va_mtl`) ให้ได้ **7 อารมณ์ + valence/arousal** ทุกเฟรม

**ที่มาของงาน:** ตัวแปลงของ THA4 อ่านค่า blendshape ของ MediaPipe แล้วแปลงเป็นท่าทาง avatar โดยตรง
ไม่ได้ระบุอารมณ์ — เมื่อวัดผลแล้ว ถ้าอ่านอารมณ์กลับจากกฎของ THA4 ได้ macro-F1 เพียง 24–26%
(ใกล้การเดา 14%) งานนี้จึงเพิ่มส่วนแยกอารมณ์ เปรียบเทียบ 13 วิธีบน 3 ชุดข้อมูล และเลือกโมเดลที่เหมาะกับเว็บแคม

## การทำงาน

```
 เฟรมจากเว็บแคม (RGB)
        │
        ▼
 MediaPipe FaceLandmarker (โหมด VIDEO, 1 หน้า) ── ตัวเดียวกับ THA4, รันครั้งเดียวต่อเฟรม
        │
        ├── 478 landmarks ──► crop หน้าสี่เหลี่ยมจัตุรัส (1.25 × กรอบ landmark) ──► 224×224
        │                                         │
        │                                         ▼
        │                     HSEmotion enet_b0_8_va_mtl (ONNX Runtime, DirectML)
        │                                         │
        │                     7 ความน่าจะเป็น + valence + arousal
        │                                         │
        │                     EMA (τ = 0.19 s) + hysteresis (0.3 s)
        │                                         ▼
        │                         ป้ายอารมณ์ + valence/arousal ที่นิ่ง
        │
        └── 52 blendshapes + head transform ──► ตัวแปลงของ THA4 ──► 45 pose parameters ของ avatar
```

1. **MediaPipe FaceLandmarker** (`models/face_landmarker_v2_with_blendshapes.task`) ให้ 3 อย่างต่อเฟรม:
   landmark 478 จุด, blendshape 52 ค่า (คล้าย Action Unit ของ FACS) และ matrix การหมุนหัว
2. **Face crop** (`emotion/face_crop.py`): หากรอบสี่เหลี่ยมของ landmark แล้วตัดภาพจัตุรัสกว้าง 1.25 เท่า
   (ทดลอง 1.0–1.6 แล้ว 1.0–1.25 ดีพอกัน) ไม่หมุน align เพราะโมเดล train บน AffectNet ซึ่งไม่ได้ align
3. **โมเดลอารมณ์** (`emotion/recognizer.py`): EfficientNet-B0 multi-task ของ HSEmotion
   — output 8 อารมณ์ (ตัด contempt ทิ้ง เหลือ 7) + valence + arousal
4. **Smoothing** (`emotion/pipeline.py`): ค่าเฉลี่ยเคลื่อนที่แบบเลขชี้กำลังตามเวลา (τ = 0.19 s เท่ากับน้ำหนัก 0.3
   ต่อเฟรมที่ 15 fps ที่ทดสอบ — ลดการสลับป้ายจาก ~2 เหลือ ~1 ครั้ง/วินาที) และ hysteresis: เปลี่ยนป้าย
   เมื่ออารมณ์ใหม่นำต่อเนื่อง 0.3 วินาที (hysteresis ยังไม่ได้วัดผลบน RAVDESS)
5. **THA4 pose** (`tha_mediapipe/`): โค้ดตัวแปลงของ THA4 (MIT) ที่ตัดส่วน GUI (wx) ออก — `convert()` ไม่ได้แก้

MediaPipe ใช้ร่วมกันทั้งสองทาง ส่วนที่เพิ่มคือโมเดลอารมณ์อย่างเดียว:
3.9 ms/หน้า (รันโมเดลเดี่ยว, RTX 4070 Laptop, DirectML) / ~14 ms ในไปป์ไลน์จริง; MediaPipe ~17 ms ที่ 1280×720

## โครงสร้างโฟลเดอร์

```
tha4-emotion-recognition/
├── README.md                 ← ไฟล์นี้
├── demo.py                   ← เดโมเว็บแคม / ไฟล์วิดีโอ
├── requirements.txt          ← สำหรับ demo + evaluation
├── requirements-export.txt   ← (ไม่บังคับ) แปลง POSTER V2 / DDAMFN++ ด้วย torch
├── emotion/                  ← ส่วนแยกอารมณ์: face_crop, recognizer (ONNX), pipeline (MediaPipe + smoothing)
├── tha_mediapipe/            ← MediaPipe front end ของ THA4 (MIT, pixiv): blendshapes → 45 pose parameters
├── models/                   ← โมเดลที่เลือกใช้ + MediaPipe face landmarker (ดู models/README.md)
├── datasets/                 ← สคริปต์ดาวน์โหลด + คำอธิบาย dataset (ตัวข้อมูลไม่อยู่ใน git)
├── evaluation/               ← สคริปต์วัดผลทั้งหมด (ดู evaluation/README.md)
└── results/                  ← ผลการทดสอบ: report.md, results.json, confusion matrix (ดู results/README.md)
```

## ติดตั้งและใช้งาน

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

python demo.py                       # เว็บแคม (กด q เพื่อออก), --mirror กลับซ้ายขวา, --camera 1 เลือกกล้อง
python demo.py --video clip.mp4      # ไฟล์วิดีโอ
python demo.py --video clip.mp4 --no-window --csv out.csv   # ไม่เปิดหน้าต่าง, บันทึกผลทุกเฟรม
```

Windows ใช้ `onnxruntime-directml` (GPU ใดก็ได้ที่รองรับ DirectX 12) — Linux/macOS เปลี่ยนเป็น `onnxruntime`
หรือ `onnxruntime-gpu`; ทั้งหมดไม่ต้องใช้ PyTorch (ใช้ได้แม้เปิด Windows Smart App Control)

### เรียกใช้ในโค้ด

```python
import emotion                      # import ก่อน cv2 (โหลด DLL ของ ONNX Runtime ก่อน)
import cv2
from emotion import EmotionPipeline

pipeline = EmotionPipeline()        # crop_scale=1.25, ema_tau=0.19, hold=0.3, tha_pose=True
cap = cv2.VideoCapture(0)
while True:
    ok, bgr = cap.read()
    if not ok:
        break
    r = pipeline.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if r.detected:
        print(r.label, r.smoothed.round(2), r.valence, r.arousal)   # r.tha_pose = 45 ค่าสำหรับ THA4
```

## ทำไมเลือก HSEmotion `enet_b0_8_va_mtl`

| เกณฑ์ | ผล |
|---|---|
| ความแม่นบนวิดีโอคนจริง (RAVDESS) | clip F1 61.4% (อันดับ 2, ห่างอันดับ 1 แค่ 0.2%), **frame F1 52.1% สูงสุด** |
| เทียบกับวิธี blendshape | สูงกว่าอย่างมีนัยสำคัญ (CI ไม่ทับกัน): MLP 37–48%, FACS cosine 23–37%, กฎ THA4 26% |
| เทียบกับ SOTA ปี 2023 | ไม่ต่างอย่างมีนัยสำคัญจาก POSTER V2 (60.4%) / DDAMFN++ (56.7%) แต่เร็วกว่า 3–4 เท่า |
| ฟีเจอร์ | ให้ **valence/arousal** ต่อเนื่อง — ใช้คุมความเข้มของสีหน้า avatar ได้ |
| ใช้งานจริง | ONNX ทางการ, 15 MB, Apache-2.0, ไม่ต้องใช้ torch |

บน SyntFER (ภาพสังเคราะห์) `enet_b0_8_best_vgaf` ได้สูงกว่า (66.1% vs 63.2%) แต่บน RAVDESS กลับต่ำกว่า —
อันดับสลับไปมาระหว่าง dataset และช่วงความเชื่อมั่นทับกัน จึงใช้ข้อมูลที่ใกล้งานจริง (RAVDESS) และฟีเจอร์เป็นตัวตัดสิน

## ผลการทดสอบ (สรุป)

รายละเอียดทั้งหมดใน [`results/README.md`](results/README.md)

| dataset | ลักษณะ | macro-F1 ของ enet_b0_8_va_mtl |
|---|---|---|
| **RAVDESS** (1,248 คลิป, 24 นักแสดง) | วิดีโอคนจริง ผ่านไปป์ไลน์เดียวกับเว็บแคม | **61.4%** ระดับคลิป [95% CI 54.8–68.0] / 52.1% ระดับเฟรม / 53.7% เมื่อมี EMA |
| SyntFER (50,396 ภาพทดสอบ) | ภาพสังเคราะห์ 224×224 | 63.2% (7 คลาส) / 67.0% (6 คลาส) |
| FER2025 (สุ่ม 53,865 ภาพ) | 75×75 ขาวดำ 98%, ปน AffectNet | 42.1% (ใช้ตรวจสอบเท่านั้น) |

ราย class บน RAVDESS (ระดับคลิป): happiness F1 88%, disgust 82%, sadness 61%, fear 51%, surprise 50%,
anger 49%, neutral 47% — anger/fear มี precision สูง (73–78%) แต่ recall ต่ำ (38%) โดยเฉพาะเมื่อแสดงเบา

## ข้อจำกัด

- RAVDESS เป็นการแสดงตามบทในสตูดิโอ (หันหน้าตรง แสงดี) และนักแสดงพูดไปด้วย — ภาพเว็บแคมจริงน่าจะยากกว่า
- ระดับเฟรมแม่นราวครึ่งเดียว; ป้ายระดับเฟรมใช้ป้ายของทั้งคลิป แต่ช่วงต้นคลิปยังเป็นหน้าเฉย จึงต่ำกว่าจริงเล็กน้อย
- สีหน้าที่แสดงเบาแม่นน้อยลง 6–11% (anger ปกติ 27% vs แรง 48%)
- ยังไม่ได้ทดสอบบน benchmark ภาพจริงมาตรฐาน (RAF-DB ต้องขอสิทธิ์) และยังไม่มีการ calibrate ต่อผู้ใช้
- โมเดลทั้งหมด train บน AffectNet — ใช้ AffectNet วัดผลไม่ได้

## อ้างอิง

- **THA4:** P. Khungurn. *Talking Head(?) Anime from a Single Image 4: Improved Model and Its Distillation.*
  arXiv:2311.17409, 2023; ตีพิมพ์ในชื่อ *Talking Head Anime 4: Distillation for Real-Time Performance.* WACV 2025.
  โค้ด: https://github.com/pkhungurn/talking-head-anime-4-demo (MIT)
- **HSEmotion / EmotiEffLib:** A. V. Savchenko, L. V. Savchenko, I. Makarov. *Classifying emotions and engagement in
  online learning based on a single facial expression recognition neural network.* IEEE TAC, 2022;
  A. V. Savchenko. *Facial Expression Recognition with Adaptive Frame Rate based on Multiple Testing Correction.*
  ICML 2023. https://github.com/sb-ai-lab/EmotiEffLib (Apache-2.0)
- **MediaPipe Face Landmarker:** https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker (Apache-2.0);
  Y. Kartynnik et al. *Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs.* CVPR Workshops 2019.
- **FACS prototype + cosine:** Aldenhoven et al. *Sensors* 26(3):1060, 2026. doi:10.3390/s26031060
- **POSTER V2:** J. Mao et al. *POSTER V2: A simpler and stronger facial expression recognition network.*
  arXiv:2301.12149, 2023.
- **DDAMFN:** S. Zhang et al. *A Dual-Direction Attention Mixed Feature Network for Facial Expression Recognition.*
  Electronics 12(17):3595, 2023.
- **SyntFER:** A. Azmoudeh et al. *On Applicability of Synthetic Datasets for Facial Expression Recognition.*
  arXiv:2605.17483, 2026.
- **RAVDESS:** S. R. Livingstone, F. A. Russo. PLoS ONE 13(5): e0196391, 2018. (CC BY-NC-SA 4.0)

## License ของส่วนประกอบ

| ส่วน | license |
|---|---|
| `tha_mediapipe/` | MIT — Copyright (c) 2024 pixiv Inc. (`tha_mediapipe/LICENSE`) |
| `models/enet_b0_8_va_mtl.onnx` | Apache-2.0 (`models/LICENSE-HSEmotion.txt`) |
| `models/face_landmarker_v2_with_blendshapes.task` | Apache-2.0 (Google MediaPipe) |
| datasets | ตามเงื่อนไขของแต่ละชุด (ดู `datasets/README.md`) — ไม่ได้แจกจ่ายใน repo นี้ |
| โค้ดส่วนอื่น | ยังไม่ได้กำหนด — เพิ่มไฟล์ `LICENSE` ก่อนเปิด repo เป็นสาธารณะ |
