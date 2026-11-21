# ผลการทดสอบความแม่นยำ

ทุกโมเดลภาพหน้า (HSEmotion, POSTER V2, DDAMFN++) train บน AffectNet และ **ไม่เคยเห็นชุดทดสอบเหล่านี้** (zero-shot)
วิธีที่ใช้ blendshape ถูก train บน SyntFER ทั้งหมด (ยกเว้นแถวที่ระบุว่า train บน RAVDESS)
ตัวชี้วัดหลักคือ **macro-F1** (เฉลี่ย F1 ทุก class เท่ากัน)

| ไฟล์ | เนื้อหา |
|---|---|
| [`ravdess/report.md`](ravdess/report.md) | **RAVDESS (ใกล้เว็บแคมที่สุด)**: ทุกวิธี, ระดับคลิป/เฟรม, EMA, การกระพริบ, CI, ablation ขนาด crop |
| [`per_class_enet_b0_8_va_mtl.md`](per_class_enet_b0_8_va_mtl.md) | precision/recall/F1 ราย class ของโมเดลที่เลือก (RAVDESS + SyntFER) |
| [`comparison.md`](comparison.md) | SyntFER: ทุกวิธี 6 และ 7 คลาส + ทดสอบข้ามวิธีสร้างภาพ |
| [`facs/report.md`](facs/report.md) | SyntFER: FACS prototype + cosine (Aldenhoven et al. 2026) แบบละเอียด |
| [`syntfer/report.md`](syntfer/report.md) | SyntFER: THA4 rules / logistic regression / MLP |
| [`fer2025_sample/`](fer2025_sample/report_enet_b0_8_va_mtl.md) | FER2025 แบบสุ่ม (ตรวจสอบเพิ่มเติม, มีข้อมูลรั่ว — ไม่ใช้เป็นตัวเลขหลัก) |
| `*/results.json` | ตัวเลขทั้งหมด (รวม confusion matrix) |

## 1. RAVDESS — วิดีโอ 24 นักแสดง, 1,248 คลิป, 69,029 เฟรม (15 fps)

ไปป์ไลน์เดียวกับเว็บแคม: MediaPipe โหมด VIDEO → crop 1.25× กรอบ landmark → โมเดล
ระดับคลิป = เฉลี่ยความน่าจะเป็นทั้งคลิป; ระดับเฟรม = สิ่งที่ avatar จะแสดง; EMA = ค่าเฉลี่ยเคลื่อนที่ (น้ำหนัก 0.3/เฟรม)

| วิธี | clip macro-F1 [95% CI] | frame F1 | frame F1 + EMA | ป้ายสลับ/วินาที (ดิบ → EMA) |
|---|---|---|---|---|
| HSEmotion enet_b2_7 | **61.6%** [56.9, 66.1] | 51.4% | 52.9% | 2.02 → 0.97 |
| **HSEmotion enet_b0_8_va_mtl (เลือกใช้)** | **61.4%** [54.8, 68.0] | **52.1%** | **53.7%** | 2.00 → 0.99 |
| POSTER V2 (Mao et al. 2023) | 60.4% [54.1, 66.5] | 51.5% | 52.8% | 1.91 → 0.95 |
| HSEmotion mobilevit_va_mtl | 60.2% [53.8, 66.1] | 51.0% | 52.1% | 1.99 → 0.96 |
| HSEmotion enet_b0_8_best_vgaf | 59.3% [53.9, 64.4] | 49.7% | 51.3% | 2.00 → 0.97 |
| HSEmotion mbf_va_mtl | 58.1% [52.6, 63.8] | 50.3% | 51.5% | 1.87 → 0.90 |
| DDAMFN++ (Zhang et al. 2023) | 56.7% [50.2, 63.0] | 48.0% | 49.0% | 1.86 → 0.90 |
| HSEmotion enet_b2_8 | 55.7% [49.0, 62.1] | 48.8% | 49.6% | 2.05 → 1.01 |
| MLP บน 52 blendshapes (train บน RAVDESS, แยกนักแสดง 6-fold) | 48.2% [43.0, 53.4] | 39.2% | 41.0% | 3.54 → 1.81 |
| MLP บน 52 blendshapes (train บน SyntFER) | 37.5% [33.4, 41.0] | 30.5% | 31.7% | 3.58 → 1.73 |
| FACS cosine, 52 blendshapes | 36.6% [32.5, 40.0] | 30.4% | 31.7% | 2.18 → 1.19 |
| THA4 rules (ตัวแปลงเดิมของ THA4) | 25.9% [22.1, 29.8] | 22.1% | 22.2% | 0.98 → 0.72 |
| FACS cosine, blendshapes ตาม Table 1 ของ paper | 23.1% [20.3, 25.8] | 22.2% | 22.4% | 1.58 → 0.78 |

CI = 95% bootstrap ข้ามนักแสดง (สุ่มนักแสดงแบบคืนที่ 1,000 รอบ) — โมเดลภาพหน้าทุกตัว CI ทับกัน (ต่างกันไม่มีนัยสำคัญ)
แต่ทุกตัวสูงกว่าวิธี blendshape อย่างมีนัยสำคัญ (CI ไม่ทับกัน)

**Ablation ขนาด crop** (enet_b0_8_best_vgaf, clip F1): 1.00× 59.5% · 1.10× 59.5% · **1.25× 59.3%** · 1.40× 58.2% · 1.60× 57.6%

### enet_b0_8_va_mtl ราย class (RAVDESS ระดับคลิป)

| อารมณ์ | precision | recall | F1 | recall ปกติ / แรง |
|---|---|---|---|---|
| happiness | 85% | 92% | **88%** | 94% / 91% |
| disgust | 83% | 81% | **82%** | 82% / 79% |
| sadness | 54% | 70% | 61% | 60% / 80% |
| fear | 78% | 38% | 51% | 23% / 53% |
| surprise | 48% | 53% | 50% | 44% / 61% |
| anger | 73% | 38% | 49% | 27% / 48% |
| neutral | 35% | 73% | 47% | 73% / – |

anger ถูกทายเป็น neutral 30%, fear ถูกทายเป็น sadness 24% — โดยเฉพาะเมื่อแสดงเบา

## 2. SyntFER — 251,980 ภาพสังเคราะห์, test split 20%

| วิธี | input | macro-F1 7 คลาส | macro-F1 6 คลาส | ms/ตัวอย่าง* |
|---|---|---|---|---|
| THA4 rules (ตัวแปลงเดิม) | blendshapes | 24.4% | – | 0.04 |
| FACS mean baseline (paper 2.7.1) | blendshapes | 23.5% | 29.3% | 0.07 |
| FACS cosine prototype (paper 2.7.2) | blendshapes | 37.1% | 41.1% | 0.01 |
| FACS cosine, 52 blendshapes | blendshapes | 40.1% | 44.1% | 0.01 |
| MLP (128, 64) บน 52 blendshapes | blendshapes | 61.8% | 66.1% | 0.15 |
| HSEmotion enet_b2_8 | ภาพหน้า | 61.3% | 65.4% | 4.4 |
| HSEmotion enet_b2_7 | ภาพหน้า | 63.2% | 66.9% | 4.6 |
| **HSEmotion enet_b0_8_va_mtl (เลือกใช้)** | ภาพหน้า | 63.2% | 67.0% | 3.1 |
| HSEmotion mobilevit_va_mtl | ภาพหน้า | 63.2% | 67.2% | 4.7 |
| POSTER V2 | ภาพหน้า | 64.9% | 68.3% | 8.8 |
| HSEmotion mbf_va_mtl | ภาพหน้า | 65.0% | 69.3% | 2.2 |
| DDAMFN++ | ภาพหน้า | 65.6% | 68.3% | 11.3 |
| HSEmotion enet_b0_8_best_vgaf | ภาพหน้า | **66.1%** | **69.5%** | 2.9 |

\* โมเดลภาพหน้า: รันทีละ 1 หน้าบน RTX 4070 Laptop (DirectML), เวลาแกว่งได้ ±30% ระหว่างรอบ

ทดสอบข้ามวิธีสร้างภาพ (7 คลาส, FineFace / GANmut / Stable Diffusion): enet_b0_8_va_mtl 39.6 / 84.1 / 24.2%
— GANmut (หน้าคนจริงจาก FFHQ) ได้สูง, Stable Diffusion ต่ำ ส่วนหนึ่งเพราะป้ายไม่ตรงกับสีหน้า

## 3. FER2025 (สุ่ม 53,865 ภาพ) — ตรวจสอบเพิ่มเติมเท่านั้น

enet_b0_8_va_mtl: accuracy 40.2%, macro-F1 42.1% (ภาพขาวดำ 98%: 41.7%, ภาพสี 2%: 50.5%)
ตัวเลขต่ำเพราะภาพ 75×75 ขาวดำ ต่างจากภาพเว็บแคมมาก — และชุดนี้รวม AffectNet ไว้ จึงไม่ใช้เป็นตัวเลขหลัก

## สรุป

1. **โมเดลภาพหน้าดีกว่าการแยกอารมณ์จาก blendshape ของ MediaPipe ชัดเจน** บนวิดีโอคนจริง (61% vs ≤48%)
   — กฎเดิมของ THA4 และ FACS cosine ใกล้เคียงการเดา (14% สำหรับ 7 คลาส)
2. **โมเดลภาพหน้าต่างกันเองไม่มีนัยสำคัญ** และอันดับสลับระหว่าง dataset → เลือกจากความเร็ว/ฟีเจอร์
3. **enet_b0_8_va_mtl**: frame F1 ดีที่สุดบน RAVDESS, ให้ valence/arousal (ใช้คุมความเข้มสีหน้า avatar), เร็ว
4. ระดับเฟรมแม่นราวครึ่งเดียว และป้ายสลับ ~2 ครั้ง/วินาที → ต้องมี smoothing (EMA ลดลงครึ่งหนึ่ง) + hysteresis
