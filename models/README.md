# Models

| ไฟล์ | คืออะไร | ที่มา | license | SHA-256 |
|---|---|---|---|---|
| `enet_b0_8_va_mtl.onnx` (15.3 MB) | **โมเดลแยกอารมณ์ที่เลือกใช้** — HSEmotion / EmotiEffLib, EfficientNet-B0 multi-task (8 อารมณ์ + valence + arousal) | https://github.com/sb-ai-lab/EmotiEffLib/tree/main/models/affectnet_emotions/onnx | Apache-2.0 (`LICENSE-HSEmotion.txt`) | `c43e056ad388d4a8dc911832b8291435b2af537f967e5870ebd731574ec7e812` |
| `face_landmarker_v2_with_blendshapes.task` (3.6 MB) | MediaPipe FaceLandmarker: 478 landmarks + 52 blendshapes + head transform (ตัวเดียวกับที่ THA4 ใช้) | https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task | Apache-2.0 | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` |

## enet_b0_8_va_mtl

- **Train:** pre-train จดจำใบหน้าบน VGGFace2 แล้ว fine-tune บน **AffectNet** (ไม่ใช่ FER-2013)
- **Input:** `input` float32 `(N, 3, 224, 224)` — ภาพหน้า RGB, resize 224, /255, normalize ด้วย ImageNet mean/std
  (0.485, 0.456, 0.406) / (0.229, 0.224, 0.225)
- **Output:** `output` float32 `(N, 10)`
  - 0–7: logits ของ anger, contempt, disgust, fear, happiness, neutral, sadness, surprise
    (เราไม่ใช้ contempt: softmax เฉพาะ 7 คลาสที่เหลือ)
  - 8: valence, 9: arousal (ประมาณ −1 … 1) — ตรวจกับ RAVDESS แล้ว: happy มี valence สูงสุด (+0.64),
    surprise/angry มี arousal สูงสุด, sad มี arousal ต่ำสุด
- **ความเร็ว:** 3.9 ms/หน้า บน RTX 4070 Laptop (DirectML, รันโมเดลอย่างเดียว), 11 ms บน CPU;
  ในไปป์ไลน์จริงที่สลับกับ MediaPipe วัดได้ ~14 ms (GPU ลดความถี่ระหว่างรอ)
- **อ้างอิง:**
  - A. V. Savchenko, L. V. Savchenko, I. Makarov. *Classifying emotions and engagement in online learning based on a
    single facial expression recognition neural network.* IEEE Trans. Affective Computing, 2022.
  - A. V. Savchenko. *Facial Expression Recognition with Adaptive Frame Rate based on Multiple Testing Correction.*
    ICML 2023 (PMLR 202).

## โมเดลอื่นที่ใช้เปรียบเทียบ (ไม่อยู่ใน git)

- HSEmotion อีก 5 ตัว: `python evaluation\download_models.py`
- POSTER V2 (Mao et al., 2023) และ DDAMFN++ (Zhang et al., 2023): ไม่มี ONNX ทางการ — แปลงด้วย
  `evaluation\export_torch_fer.py` (ต้องใช้ torch, ดู `evaluation/README.md`)
