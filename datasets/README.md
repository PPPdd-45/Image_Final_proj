# Datasets ที่ใช้วัดผล

ไฟล์ข้อมูลจริง **ไม่ได้อยู่ใน git** เพราะใหญ่เกินไป (รวม ~9 GB) และแต่ละชุดมีเงื่อนไขการแจกจ่ายของตัวเอง
โฟลเดอร์ย่อย (`SyntFER/`, `RAVDESS/`) ถูก `.gitignore` ไว้ — ใช้สคริปต์ในโฟลเดอร์นี้ดาวน์โหลดใหม่ได้

| dataset | ใช้ทำอะไร | ขนาด | license | ดาวน์โหลด |
|---|---|---|---|---|
| **SyntFER** | เทียบทุกวิธีบนภาพนิ่ง 7 อารมณ์ (ภาพสังเคราะห์) | 255,657 ภาพ, 2.7 GB | MIT (repo); ชุด curated ตามข้อตกลงใน paper | `download_syntfer.ps1` |
| **RAVDESS** | ทดสอบแบบเว็บแคม: วิดีโอหน้าคนจริง ทีละเฟรม | 1,440 คลิป, 6.3 GB | CC BY-NC-SA 4.0 | `download_ravdess.ps1` |
| **FER2025** | เฟส 2: ทดลอง image processing + fine-tune (`image_processing/fer2025_*`, `fer_finetune/`) | 1,589,810 ภาพ, 9.46 GB (หรือสุ่ม 53,865 ภาพผ่าน HTTP Range) | CC BY-NC 4.0 (อ้าง) | `download_fer2025.ps1` |

## 1. SyntFER

- **ที่มา:** Azmoudeh, Sarıtaş, Yıldırım, Ekenel. *On Applicability of Synthetic Datasets for Facial Expression
  Recognition.* arXiv:2605.17483, 2026. https://github.com/AliAZ98/SyntFER
- **เนื้อหา:** ภาพหน้า 224×224 สร้างด้วย 5 วิธี (`fineface`, `finefaceV2`, `GANmut-F`, `GANmut-V`, `Stable Diffusion`)
  แต่ละวิธีมี 7 โฟลเดอร์อารมณ์ (`angry, disgusted, fearful, happy, neutral, sad, surprised`)
  — GANmut ใช้หน้าคนจริงจาก FFHQ มาแก้สีหน้า ส่วนที่เหลือสร้างจาก diffusion ทั้งภาพ
- **โครงสร้าง:** `datasets/SyntFER/images/<วิธี>/<อารมณ์>/*.jpg`
- **จำนวนต่อวิธี:** GANmut-V 69,675 / GANmut-F 69,666 / Stable Diffusion 45,488 / finefaceV2 38,281 / fineface 32,547
- **การใช้:** MediaPipe ตรวจเจอหน้า 98.6% (251,980 ภาพ) ทุกวิธีใช้ภาพชุดเดียวกัน แบ่ง train/test 80/20 แบบ stratified
  (`random_state=0`) และทดสอบข้ามวิธีสร้างภาพ (train บน 2 กลุ่ม ทดสอบบนกลุ่มที่เหลือ)
- **ข้อควรระวัง:** ป้ายบางส่วนไม่ตรงกับสีหน้า (เช่น ภาพ Stable Diffusion ที่ติดป้าย surprise แต่ไม่ได้ตกใจ)

## 2. RAVDESS

- **ที่มา:** Livingstone & Russo. *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS).*
  PLoS ONE 13(5): e0196391, 2018. https://zenodo.org/records/1188976
- **เนื้อหา:** นักแสดง 24 คน (ชาย 12 หญิง 12) พูดประโยคสั้น 2 ประโยค ด้วย 8 อารมณ์ 2 ระดับความแรง
  วิดีโอ 1280×720 30 fps หันหน้าตรง ฉากหลังขาว — เก็บเฉพาะวิดีโอไม่มีเสียงของ speech (`02-01-*.mp4`)
- **ชื่อไฟล์:** `modality-vocal-emotion-intensity-statement-repetition-actor.mp4`
  - emotion: 01 neutral, 02 calm, 03 happy, 04 sad, 05 angry, 06 fearful, 07 disgust, 08 surprised
  - intensity: 01 normal, 02 strong (neutral มีแค่ normal)
- **โครงสร้าง:** `datasets/RAVDESS/Actor_01 … Actor_24/02-01-*.mp4` (คนละ 60 คลิป)
- **การใช้:** ตัด calm ออก (ไม่มีคลาสนี้ในโมเดล) เหลือ 1,248 คลิป อ่านทุกเฟรมที่ 2 (15 fps) = 69,029 เฟรม
  ผ่าน MediaPipe โหมด VIDEO แบบเดียวกับเว็บแคม
- **ข้อควรระวัง:** เป็นการแสดงตามบท (posed) และนักแสดงพูดไปด้วย แสง/ฉากดีกว่าเว็บแคมจริง

## 3. FER2025 (เฟส 2: ทดลอง image processing + fine-tune)

- **ที่มา:** https://huggingface.co/datasets/linkyle910125/FER2025 (re-upload ของ `imadhavan/FER2025`, ไม่มี paper) · CC BY-NC 4.0
- **ขนาด:** 1,589,810 ภาพ 7 คลาส เก็บเป็นไฟล์ tar คลาสละไฟล์ (รวม 9.46 GB) มีแค่ split train ไม่มี test ทางการ
- **ดาวน์โหลด** (ล็อกเวอร์ชันที่ commit `d187cd3` + ตรวจ SHA-256 ทุกไฟล์, โหลดต่อจากที่ค้างได้):
  ```powershell
  powershell -ExecutionPolicy Bypass -File datasets\download_fer2025.ps1                          # → datasets\FER2025\*.tar (image_processing/fer2025_*)
  powershell -ExecutionPolicy Bypass -File datasets\download_fer2025.ps1 -Dest fer_finetune\data\raw  # สำหรับ fer_finetune/
  ```
  บน macOS/Linux ใช้ `bash fer_finetune/scripts/download_dataset.sh` (ไฟล์และ checksum ชุดเดียวกัน)
- **โครงสร้าง:** `datasets/FER2025/{Angry,Disgust,Fear,Happy,Neutral,Sad,Surprise}.tar` — ไม่ต้องแตกไฟล์ สคริปต์อ่านภาพจาก tar ตรง ๆ
  ชื่อไฟล์ข้างในเป็น `*.jpg` ทั้งหมดแต่ส่วนใหญ่เป็น PNG จริง (ให้ decode ตามเนื้อไฟล์) และมีทั้งภาพขาวดำและสี
- **ข้อควรระวัง:**
  - รวม FER2013 + **AffectNet** + CK+ + RAF-DB — AffectNet คือชุดที่ HSEmotion ใช้ train จึงอาจมีข้อมูลรั่วในการวัด zero-shot
  - ภาพทั้งหมด 75×75 และ 98% เป็นขาวดำ, มีภาพซ้ำจำนวนมาก (augment หมุน/ครอป/กลับด้าน และเฟรมวิดีโอติดกัน)
    → `fer_finetune/` แบ่ง train/val/test ตามกลุ่มภาพซ้ำ (exact hash + pHash) และรายงานชุด strict แยก
  - การแจกจ่าย AffectNet/RAF-DB ต่อน่าจะขัดเงื่อนไขของชุดต้นฉบับ: ใช้เพื่องานวิจัย/การเรียนเท่านั้น
- **ไม่อยากโหลด 9 GB:** `evaluation/evaluate_fer2025_sample.py` ดึงเฉพาะ 5 ช่วงไบต์ × 8 MB ต่อไฟล์ tar (HTTP Range)

## ชุดที่ไม่ได้ใช้ และเหตุผล

- **AffectNet** — ใช้ทดสอบไม่ได้ เพราะทุกโมเดลที่เทียบ (HSEmotion, POSTER V2, DDAMFN++) train บนชุดนี้
- **FER-2013** — ภาพ 48×48 ขาวดำ ไม่ใกล้กับภาพเว็บแคม (ถ้าจะรายงาน ควรใช้ test set ทางการ PrivateTest)
- **RAF-DB** — เหมาะเป็น benchmark ภาพจริง แต่ต้องขอสิทธิ์จากผู้จัดทำ (สำเนาบน Hugging Face ไม่เป็นทางการ)
