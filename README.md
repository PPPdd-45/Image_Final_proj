# Real-Time Facial Emotion Recognition and Dynamic Blendshape Retargeting for VTuber Avatars

**2110651 Digital Image Processing · Final Project**

อ่านอารมณ์จากเว็บแคมแบบ real-time ให้ avatar อนิเมะของ
[Talking Head(?) Anime 4 (THA4)](https://github.com/pkhungurn/talking-head-anime-4-demo):
MediaPipe (ตัวเดียวกับ THA4) → HSEmotion `enet_b0_8_va_mtl` → **7 อารมณ์ + valence/arousal ทุกเฟรม**

| สมาชิก | รหัสนิสิต | บทบาท |
|---|---|---|
| นายปณชัย ดวงมณี | 6870168221 | Research |
| นายณภัทร ดุษฎี | 6870078421 | Image Processing |
| นายเตโชดม โฉมกิจ | 6870110821 | Evaluator |

## ปัญหา: avatar ขยับหน้าตามได้ แต่ไม่รู้ว่าเรารู้สึกอะไร

ตัวแปลงของ THA4 อ่าน blendshape ของ MediaPipe แล้วแปลงเป็นท่าทาง avatar ตรง ๆ โดยไม่รู้อารมณ์

| วิธี | macro-F1 บน RAVDESS |
|---|---|
| อ่านอารมณ์ย้อนจากกฎแปลงท่าทางของ THA4 | 25.9% |
| เดาสุ่ม 7 คลาส | 14.3% |
| **เติม HSEmotion (งานนี้)** | **61.4%** (clip) · เวลาเพิ่ม ~4 ms/หน้า เพราะใช้ MediaPipe ตัวเดิม |

เป้าหมาย: emotion module ที่ต่อจาก front end ของ THA4 ได้ทันที

## Pipeline: จากเฟรมกล้องสู่ป้ายอารมณ์

```
 Webcam (RGB) ──► MediaPipe FaceLandmarker (~17 ms, ตัวเดียวกับ THA4, รันครั้งเดียวต่อเฟรม)
                        │
                        ├── 478 landmarks ──► face crop 1.25 × กรอบ landmark ──► 224×224
                        │                                │
                        │                                ▼
                        │           HSEmotion EfficientNet-B0 (ONNX Runtime + DirectML, 3.9 ms)
                        │                                │
                        │           softmax 7 อารมณ์ + valence + arousal
                        │                                │
                        │           EMA (τ = 0.19 s) + hysteresis (ค้าง 0.3 s)
                        │                                ▼
                        │                  ป้ายอารมณ์ + valence/arousal ที่นิ่ง
                        │
                        └── 52 blendshapes + head transform ──► ตัวแปลงของ THA4 (เดิม) ──► 45 pose ของ avatar
```

| ส่วน | ไฟล์ | รายละเอียด |
|---|---|---|
| MediaPipe | `models/face_landmarker_v2_with_blendshapes.task` | landmark 478 จุด, blendshape 52 ค่า, matrix การหมุนหัว |
| Face crop | `emotion/face_crop.py` | กรอบสี่เหลี่ยมของ landmark ขยาย 1.25 เท่าเป็นจัตุรัส ไม่หมุน align (AffectNet ไม่ได้ align) |
| โมเดล | `emotion/recognizer.py` | input 224×224 RGB, /255, ImageNet mean/std · output 8 logits (ตัด contempt → 7) + valence + arousal |
| Smoothing | `emotion/pipeline.py` | EMA ตามเวลา ลดการสลับป้ายจาก ~2 เหลือ ~1 ครั้ง/วินาที · hysteresis 0.3 s |
| THA4 pose | `tha_mediapipe/` | ตัวแปลงของ THA4 (MIT) ที่ตัด GUI ออก · 45 pose = สีหน้า 39 + หัว/ลำตัว 6 |

เวลาวัดบน RTX 4070 Laptop: โมเดลอย่างเดียว 3.9 ms/หน้า, ในไปป์ไลน์จริง ~14 ms

## ชุดข้อมูลและบทบาท

7 คลาส: anger · disgust · fear · happiness · neutral · sadness · surprise

| Dataset | บทบาท | ขนาด / ที่มา | ภาพ input |
|---|---|---|---|
| **RAVDESS** | **เฟส 1: เลือกโมเดล** (zero-shot, เทียบ 13 วิธี) และตรวจข้ามชุด | 1,248 คลิปวิดีโอ (ตัด calm), นักแสดง 24 คน ชาย 12 หญิง 12 (Livingstone & Russo 2018) | วิดีโอสี 1280×720 → MediaPipe → crop หน้า 224×224 |
| **FER2025** | **เฟส 2: ทดลอง image processing + fine-tune** | Hugging Face, 1,589,810 ภาพ รวม FER2013, AffectNet, CK+, RAF-DB | face crop 75×75, ขาวดำ 98% |
| SyntFER | เทียบวิธีที่ใช้ blendshape | ภาพสังเคราะห์ 251,980 ภาพ | 224×224 |

**ทำไมใช้สองชุด:** RAVDESS ใกล้งานจริงที่สุด (วิดีโอคนจริงผ่าน pipeline เดียวกับเว็บแคม) จึงใช้เลือกโมเดล
แต่มีแค่ 24 คน FER2025 มีภาพมากและคนหลากหลายกว่า จึงใช้เป็นชุดหลักของการทดลองและการ fine-tune
FER2025 ไม่ได้ถูกใช้ตอนเลือกโมเดล

## เฟส 1: เลือกโมเดลบน RAVDESS

| วิธี | input | clip F1 [95% CI] | frame F1 | ms/ภาพ |
|---|---|---|---|---|
| **HSEmotion `enet_b0_8_va_mtl`** ✦ | ภาพ | **61.4** [54.8, 68.0] | **52.1** | 3.1 |
| POSTER V2 (2023) | ภาพ | 60.4 [54.1, 66.5] | 51.5 | 8.8 |
| DDAMFN++ (2023) | ภาพ | 56.7 [50.2, 63.0] | 48.0 | 11.3 |
| MLP (เทรนบน RAVDESS, CV แยกนักแสดง) | blendshape | 48.2 [43.0, 53.4] | 39.2 | 0.15 |
| FACS cosine (52 blendshapes) | blendshape | 36.6 [32.5, 40.0] | 30.4 | 0.01 |
| กฎของ THA4 | blendshape | 25.9 [22.1, 29.8] | 22.1 | 0.04 |

**เหตุผลที่เลือก HSEmotion:**
- **โมเดลภาพชนะวิธี blendshape ขาด:** +13 pp และ CI ไม่ทับกัน
- **โมเดลภาพด้วยกันต่างกันไม่มีนัยสำคัญ:** จึงตัดสินที่ frame F1 สูงสุด, ความเร็ว (เร็วกว่าตัวอื่น 3–4 เท่า), valence/arousal ที่ใช้คุมความเข้มของสีหน้า avatar ได้ และการ deploy ง่าย (ONNX ทางการ 15 MB, Apache-2.0, ไม่ต้องใช้ torch)

รายละเอียดอยู่ใน [`results/README.md`](results/README.md)

## เฟส 2: ทดลองบน FER2025

### Image processing ตอนใช้งาน: ไม่ช่วย

ไล่พารามิเตอร์บน sample คงที่ 2,100 ภาพ (300 ภาพต่อคลาส) ด้วยโค้ดใน [`image_processing/`](image_processing/README.md)

| การทดลอง | ผล |
|---|---|
| วิธีขยายภาพ 75→224 (7 แบบ) | `INTER_AREA` เดิมดีที่สุด (51.2%) แบบอื่นตกอย่างมีนัยสำคัญ |
| Restoration 5 filter (auto gamma, gray-world, NL-means, deblock, unsharp) | ไม่มีตัวไหนดีกว่าไม่แก้ ยิ่งแรงยิ่งแย่ (NL-means h 15: 51.2 → 40.3%) |
| Quality filter (แก้เฉพาะภาพที่แย่) | ดีที่สุด +0.0 pp ไม่มีนัยสำคัญ ยิ่งแตะภาพมากยิ่งแย่ |
| CLAHE ตาม threshold ความสว่าง (9 ค่า) | ไม่มีค่าไหนสูงกว่า baseline 56.3% |

ผลไปทางเดียวกับ RAVDESS 24 นักแสดง ([`image_processing/results/summary_24actors.md`](image_processing/results/summary_24actors.md)
และ E0–E5 ใน [`e_series.md`](image_processing/results/e_series.md)):
- CLAHE, gamma และการ align ไม่ช่วย
- non-local means ทำให้แย่ลงอย่างมีนัยสำคัญ ส่วน bilateral ไม่ทำให้แย่ลง

### Fine-tune ทีละขั้น: 45.5% → 71.3%

โค้ดและผลอยู่ใน [`fer_finetune/`](fer_finetune/README.md)
- **Test set:** 17,500 ภาพ แบ่ง train/val/test ตามกลุ่มภาพซ้ำ (exact hash + pHash รวมภาพกลับด้านและหมุน) กันข้อมูลรั่ว
- **ชุด strict:** ภาพ test 14,621 ภาพที่ไม่มีสำเนาในชุดเทรนใด ๆ

| step | เทคนิค | accuracy | macro-F1 | F1 (strict) | ms/ภาพ* |
|---|---|---|---|---|---|
| 0 | Pretrained ไม่ fine-tune | 45.5 | 45.4 | 44.2 | 9.9 |
| 1 | Fine-tune ไม่ augment | 54.8 | 54.8 | 52.2 | 9.3 |
| 2 | + augmentation | 57.5 | 57.6 | 55.3 | 9.3 |
| 3 | + เฉลี่ยกับภาพกลับซ้ายขวา (flip TTA) | 58.2 | 58.3 | 56.0 | 17.4 |
| 4 | + ข้อมูลเพิ่ม 195k ภาพ (ตัดภาพซ้ำ) | 70.1 | 70.1 | 69.2 | 17.4 |
| 5 | + label cleaning (ไม่ใช้ เพราะแย่ลง) | 68.1 | 68.1 | 67.2 | 17.4 |
| **6** | **step 4 + เฉลี่ย 2 โมเดล (Deep Ensembles)** | **71.3** | **71.3** | **70.4** | 33.3 |

\* Apple M4 (MPS), ทีละภาพ · step 1–6 ใช้ input 112 px

**Augmentation ที่ใช้ตอนเทรนเท่านั้น (ภาพตอนใช้งานไม่ถูกแตะ):**
- เรขาคณิต: flip p 0.5, หมุน ±10°, zoom 0.9–1.1×, เลื่อน ±6%
- แสง: brightness ±0.2, contrast 0.8–1.2×

**ข้อสรุปของเฟส 2:**
- การแก้ภาพตอนใช้งานไม่ได้ผล
- สิ่งที่ได้ผลคือให้โมเดลเห็นภาพหลากหลายตอนเทรน และใช้ข้อมูลเทรนมากขึ้น (+11.9 pp)

### วิเคราะห์โมเดลสุดท้าย (step 6, FER2025 test)

| อารมณ์ | Precision | Recall | F1 | AP |
|---|---|---|---|---|
| Happy | 83.4 | 82.6 | **83.0** | 90.5 |
| Disgust | 76.7 | 69.3 | 72.8 | 80.2 |
| Surprise | 71.1 | 73.8 | 72.4 | 79.7 |
| Neutral | 67.3 | 77.0 | 71.8 | 77.8 |
| Fear | 71.9 | 66.4 | 69.1 | 76.8 |
| Angry | 67.4 | 67.0 | 67.2 | 73.6 |
| Sad | 62.7 | 63.2 | **63.0** | 69.7 |

- **คู่ที่สับสนบ่อย:**
  - Sad → Neutral 11.1%
  - Fear → Surprise 10.9% และ Fear → Sad 9.6%
  - Disgust → Sad 8.6% และ Disgust → Angry 7.3%
- **Precision–recall:** ทุกคลาสแม่นมากเมื่อโมเดลมั่นใจสูง เหมาะกับ VTuber app ที่เปลี่ยนสีหน้าเฉพาะตอนมั่นใจ
- **Filter ชั้น conv สุดท้าย:**
  - filter ที่โหวตให้ Happy จับบริเวณปากเสมอ เพราะรอยยิ้มเป็น feature ที่ชัด
  - filter ของ Sad จับหลายบริเวณไม่แน่นอน จึงสับสนกับ Fear
- รูปและตัวเลขอยู่ใน `fer_finetune/outputs/` และ `fer_finetune/notebooks/final_summary.ipynb`

### ตรวจข้ามชุด: fine-tune บน RAVDESS

- **โมเดล FER2025 ใช้กับ RAVDESS ตรง ๆ แย่ลง:** clip F1 จาก 54.5% เหลือ 23.6% บนนักแสดง 21–24
- **เริ่มจากโมเดล FER2025 แล้ว fine-tune ต่อบน RAVDESS ดีที่สุด:** clip F1 61.5% ([`fer_finetune/outputs/ravdess_results.md`](fer_finetune/outputs/ravdess_results.md))
- **fine-tune จาก HSEmotion บน RAVDESS อย่างเดียว:** test clip F1 +8.3 pp แต่ FER2025 ตกจาก 43% เหลือ 23–31% คือโมเดลลืมความรู้เดิม ([`image_processing/results/finetune.md`](image_processing/results/finetune.md))
- **ข้อสรุป:** โมเดลที่ fine-tune บนชุดหนึ่งไม่ได้ดีขึ้นบนอีกชุดโดยอัตโนมัติ ต้องตรวจบนข้อมูลที่ใกล้งานจริงเสมอ

## โครงสร้างโฟลเดอร์

```
Image_Final_proj/
├── README.md                 ← ไฟล์นี้
├── demo.py                   ← เดโมเว็บแคม / ไฟล์วิดีโอ
├── requirements.txt          ← สำหรับ demo + evaluation
├── requirements-export.txt   ← (ไม่บังคับ) แปลง POSTER V2 / DDAMFN++ ด้วย torch
├── emotion/                  ← ส่วนแยกอารมณ์ของแอป: face_crop, recognizer (ONNX), pipeline (MediaPipe + smoothing)
├── tha_mediapipe/            ← MediaPipe front end ของ THA4 (MIT, pixiv): blendshapes → 45 pose parameters
├── models/                   ← โมเดลที่ใช้ในแอป + MediaPipe face landmarker (ดู models/README.md)
├── datasets/                 ← สคริปต์ดาวน์โหลด + คำอธิบาย dataset (ตัวข้อมูลไม่อยู่ใน git)
├── evaluation/               ← เฟส 1: วัดผล 13 วิธีบน RAVDESS / SyntFER / FER2025 (ดู evaluation/README.md)
├── results/                  ← ผลของเฟส 1 (ดู results/README.md)
├── image_processing/         ← image processing บน RAVDESS + FER2025, E0–E5, เตรียมข้อมูลเทรน RAVDESS (ดู image_processing/README.md)
└── fer_finetune/             ← เฟส 2: fine-tune บน FER2025 (+ RAVDESS) และการวิเคราะห์ (ดู fer_finetune/README.md)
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
หรือ `onnxruntime-gpu`; แอปไม่ต้องใช้ PyTorch (ใช้ได้แม้เปิด Windows Smart App Control)
ส่วน `fer_finetune/` ต้องใช้ PyTorch (ดู `fer_finetune/README.md`)

**หมายเหตุ:** แอปยังใช้ HSEmotion ตัว pretrained (`models/enet_b0_8_va_mtl.onnx`, input 224 px)
โมเดล fine-tune ของเฟส 2 ยังไม่ได้ export เป็น ONNX และใช้ input 112 px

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

## ข้อจำกัด

**ด้านข้อมูล**
- **FER2025 รวม AffectNet ไว้ด้วย:** HSEmotion เทรนบน AffectNet มาก่อน ตัวเลข zero-shot บน FER2025 จึงอาจสูงเกินจริงบางส่วน (การ fine-tune แบ่งข้อมูลตามกลุ่มภาพซ้ำ และรายงานชุด strict แยกไว้)
- **FER2025 ไม่เหมือนภาพจากแอป:** ภาพขาวดำ 75×75 ส่วนเว็บแคมเป็นวิดีโอสี ไม่มี paper อธิบายวิธีสร้าง และมีภาพ augment ซ้ำ
- **RAVDESS เป็นการแสดงตามบทในสตูดิโอ:** นักแสดงพูดไปด้วย ภาพเว็บแคมจริงน่าจะยากกว่า

**ด้านโมเดล**
- โมเดลเทรนบนภาพนิ่ง ไม่ดูลำดับเวลา (ใช้ EMA ช่วยแทน)
- สีหน้าที่แสดงเบาแม่นน้อยลง
- Sad, Angry และ Fear ยังสับสนกันเพราะมี feature ร่วม (คิ้วกดลง เม้มปาก)
- ensemble 2 โมเดลแม่นขึ้น 1.2 pp แต่ช้าลงประมาณ 2 เท่า แอปจึงใช้โมเดลเดียว

**ยังไม่ได้ทำ**
- ทดสอบกับวิดีโอเว็บแคมของผู้ใช้จริง
- per-user calibration ในแอป (ลองบน RAVDESS แล้ว +2.3 pp ไม่มีนัยสำคัญ)

## อ้างอิง

1. P. Khungurn. *Talking Head(?) Anime from a Single Image 4: Improved Model and Its Distillation.* arXiv:2311.17409, 2023; WACV 2025.
   โค้ด: https://github.com/pkhungurn/talking-head-anime-4-demo (MIT)
2. A. V. Savchenko, L. V. Savchenko, I. Makarov. *Classifying Emotions and Engagement in Online Learning Based on a Single
   Facial Expression Recognition Neural Network.* IEEE Trans. Affective Computing, 2022.
3. A. V. Savchenko. *Facial Expression Recognition with Adaptive Frame Rate based on Multiple Testing Correction.* ICML 2023.
   https://github.com/sb-ai-lab/EmotiEffLib (Apache-2.0)
4. FER2025 dataset. https://huggingface.co/datasets/linkyle910125/FER2025 (CC BY-NC 4.0)
5. B. Lakshminarayanan, A. Pritzel, C. Blundell. *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.* NeurIPS 2017.
6. Y. Kartynnik et al. *Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs.* CVPR Workshops 2019 (MediaPipe).
7. M. Tan, Q. Le. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML 2019.
8. S. R. Livingstone, F. A. Russo. *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS).* PLoS ONE 13(5): e0196391, 2018. (CC BY-NC-SA 4.0)
9. J. Mao et al. *POSTER V2: A simpler and stronger facial expression recognition network.* arXiv:2301.12149, 2023.
10. S. Zhang et al. *A Dual-Direction Attention Mixed Feature Network for Facial Expression Recognition.* Electronics 12(17):3595, 2023.
11. Aldenhoven et al. FACS prototype + cosine. *Sensors* 26(3):1060, 2026. doi:10.3390/s26031060
12. A. Azmoudeh et al. *On Applicability of Synthetic Datasets for Facial Expression Recognition.* arXiv:2605.17483, 2026. (SyntFER)

## License ของส่วนประกอบ

| ส่วน | license |
|---|---|
| `tha_mediapipe/` | MIT — Copyright (c) 2024 pixiv Inc. (`tha_mediapipe/LICENSE`) |
| `models/enet_b0_8_va_mtl.onnx` | Apache-2.0 (`models/LICENSE-HSEmotion.txt`) |
| `models/face_landmarker_v2_with_blendshapes.task` | Apache-2.0 (Google MediaPipe) |
| datasets | RAVDESS CC BY-NC-SA 4.0, FER2025 CC BY-NC 4.0 (แหล่งย่อยมีเงื่อนไขเฉพาะงานวิจัย) — ไม่ได้แจกจ่ายใน repo นี้ |
| โค้ดส่วนอื่น | ยังไม่ได้กำหนด — เพิ่มไฟล์ `LICENSE` ก่อนเปิด repo เป็นสาธารณะ |
