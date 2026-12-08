# Image processing: ทำให้ไปป์ไลน์แยกอารมณ์ทนต่อภาพจริงมากขึ้น

โฟลเดอร์นี้รวมการทดลองฝั่ง **image processing ล้วน** (ไม่ train โมเดลใหม่ ไม่แก้ output ของโมเดล)
กับโมเดลที่เลือกใช้ `enet_b0_8_va_mtl` บน RAVDESS โดยใช้ cache ภาพหน้าจาก `evaluation/extract_ravdess.py`

## สรุปการวิเคราะห์: ปัญหาและวิธีแก้

| # | ปัญหาที่พบ | หลักฐาน | วิธีที่เลือก | ทำไมแก้ได้ |
|---|---|---|---|---|
| 0 | ผลต่างเล็ก ๆ (1–2%) วัดไม่ออก | CI ของ clip F1 กว้างประมาณ ±6.6% และการเทียบ CI สองช่วงที่แยกกันไม่ใช่การทดสอบที่ถูกต้อง | **Paired bootstrap** (`common.py`) | สุ่มนักแสดงชุดเดียวกันให้ทั้งสองเงื่อนไข ความต่างระหว่างนักแสดงจึงหักล้างกันเอง CI ของผลต่างแคบลงมาก |
| 1 | แอปเว็บแคมย่อภาพหน้าแบบมี aliasing และไม่ใช่ไปป์ไลน์เดียวกับที่ใช้วัดผล | `crop_face(..., 224)` ใช้ bilinear ย่อจากภาพเต็มลง 224 ในขั้นเดียวโดยไม่ low-pass ก่อน ส่วนตัวเลข 61.4% วัดจากอีกเส้นทาง (320px → JPEG → `INTER_AREA`) ทดสอบกับ zone plate ที่ย่อ 3.3 เท่า: bilinear สร้างลวดลายปลอม (ค่าเบี่ยงเบนเฉลี่ย 51.9) ส่วน `INTER_AREA` เหลือ 6.6 | **Anti-aliased crop** (step 1): ตัดสี่เหลี่ยมที่ความละเอียดเต็มก่อน แล้วค่อยย่อด้วย `INTER_AREA` | `INTER_AREA` เฉลี่ยทุก pixel ที่ตกในช่องเป้าหมาย ทำหน้าที่เป็น low-pass filter ก่อน sampling (หลัก Nyquist) |
| 2 | RAVDESS ถ่ายในสตูดิโอ ตัวเลข 61.4% จึงเป็นค่าเพดาน | ภาพเว็บแคมจริงมีทั้งแสงน้อย สีเพี้ยน noise หน้าไกล และการบีบอัด ส่วน FER2025 ภาพขาวดำได้ 41.7% ภาพสีได้ 50.5% | **Degraded RAVDESS** (step 2): จำลองปัญหา 5 แบบ แล้ววัดว่าผลตกเท่าไร | ได้ benchmark ที่ใช้วัดว่า step 3–4 กู้คืนได้จริงไหม |
| 3 | ภาพเสื่อมคุณภาพทำให้โมเดลพลาด | (วัดใน step 2) | **Restoration** (step 3): `auto_gamma` และ CLAHE สำหรับภาพมืด, gray-world สำหรับสีเพี้ยน, non-local means สำหรับ noise และ JPEG, unsharp mask สำหรับภาพเบลอ | แก้ทีละสาเหตุที่ระดับ pixel และมี harm check ว่า filter ไม่ทำให้ภาพปกติแย่ลง |
| 4 | ใช้ filter กับทุกภาพแล้วภาพดีพัง | step 3: denoise บนภาพปกติทำให้ F1 ตก 6.8 pp และการใช้ทุก filter กับภาพปกติทำให้ recall ของ neutral ตกจาก 88% เหลือ 62% | **Quality filter** (step 4): วัดคุณภาพภาพ 5 ค่าแบบไม่ต้องมีภาพอ้างอิง แล้วแก้เฉพาะภาพที่แย่กว่า 99% ของภาพปกติ | ภาพดีไม่ถูกแตะ ภาพที่แย่ได้ filter ตรงกับปัญหาของมัน |

ข้อผิดพลาดที่ image processing แก้ไม่ได้โดยตรง (อยู่นอกขอบเขตของโฟลเดอร์นี้):
- anger กับ fear ตอนแสดงเบาถูกทายเป็น neutral หรือ sadness (recall 27% / 23%)
- neutral ถูกทายเป็น surprise เพราะนักแสดงพูดไปด้วย ปากที่อ้าตอนพูดดูเหมือนตกใจ

ขั้นต่อไปที่เสนอสำหรับเรื่องนี้คือ expression magnification ด้วย landmark warp (step 5 ซึ่งยังไม่ได้ทำ)

## ไฟล์

```
image_processing/
├── README.md
├── common.py                  ส่วนที่ทุก step ใช้ร่วมกัน: โหลดข้อมูล, รันโมเดล + cache, metrics, paired bootstrap, เขียน report
├── step0_baseline.py          รันโมเดลโดยไม่มี image processing และตรวจว่าได้ 61.4% ตรงกับที่รายงานไว้
├── step1_antialias_crop.py    crop แบบ anti-aliased (อ่านวิดีโอใหม่ทั้งหมด)
├── step2_degradation.py       ฟังก์ชันจำลองภาพเสื่อมคุณภาพ 5 แบบ + วัดผลกระทบ
├── step3_restoration.py       filter สำหรับกู้ภาพ ใช้กับทุกภาพ + วัดว่ากู้คืนได้เท่าไร + harm check บนภาพปกติ
├── step4_quality_filter.py    ตรวจว่าภาพไหนแย่และแย่แบบไหน แล้วแก้เฉพาะภาพนั้น (ใช้ฟังก์ชันจาก step 2–3)
├── fer2025_common.py          FER2025: โหลด sample, รันโมเดล + cache, accuracy, paired bootstrap, เขียน report
├── fer2025_step0_baseline.py  FER2025: สุ่ม sample 300 ภาพ/คลาส จากไฟล์ tar + baseline
├── fer2025_step1_resize.py    FER2025: วิธีขยายภาพ 75→224 (interpolation, pre-blur)
├── fer2025_step2_degradation.py  FER2025: ความแรงของภาพเสื่อมแต่ละแบบ vs accuracy
├── fer2025_step3_restoration.py  FER2025: พารามิเตอร์ของ filter แต่ละตัว (ใช้กับทุกภาพ)
├── fer2025_step4_quality_filter.py  FER2025: threshold ของตัวตรวจคุณภาพ → จำนวนภาพที่ถูกแก้ + accuracy
├── results/                   (สร้างตอนรัน) report .md / .json / ภาพตัวอย่าง .png → commit ได้
└── cache/                     (สร้างตอนรัน) output ของโมเดล .npy → ไม่เข้า git, ลบทิ้งได้
```

ทุก step มีโครงสร้างเหมือนกันคือ docstring (ปัญหา → วิธี → วิธีรัน) → ฟังก์ชัน image processing → `main()` ที่ทำการทดลอง

## วิธีรัน

รันจากโฟลเดอร์รากของ repo ตามลำดับนี้ (เวลาที่ระบุเป็นค่าประมาณ ขึ้นกับเครื่อง)

```bash
pip install -r requirements.txt            # บน macOS/Linux ให้เปลี่ยน onnxruntime-directml เป็น onnxruntime

# เตรียมข้อมูล (ครั้งเดียว): โหลด RAVDESS ตาม datasets/README.md แล้ว
python evaluation/extract_ravdess.py datasets/RAVDESS results/ravdess          # ประมาณ 7 นาที

python image_processing/step0_baseline.py              # ทุกเฟรม: ต้องได้ "Reproduces ...: yes"
python image_processing/step0_baseline.py --every 3    # baseline ของชุด 5 fps ที่ step 2–4 ใช้
python image_processing/step1_antialias_crop.py        # อ่านวิดีโอใหม่ ประมาณ 10–20 นาที (ทดสอบเร็ว: --actors 1 2 3 4)
python image_processing/step2_degradation.py
python image_processing/step3_restoration.py           # ใช้ cache ของ step 2 (--every ต้องเท่ากัน); denoise ช้าที่สุด
python image_processing/step4_quality_filter.py
```

`--every 3` (ค่าเริ่มต้นของ step 2–4) ใช้ทุกเฟรมที่ 3 ทำให้เร็วขึ้น 3 เท่า ส่วน clip F1 เปลี่ยนไม่มาก
ถ้าจะใช้ตัวเลขลงรายงานฉบับสุดท้าย ให้รันซ้ำด้วย `--every 1`

### FER2025: ปรับพารามิเตอร์ทีละค่า

ใช้ฟังก์ชัน image processing ชุดเดียวกับ step 2–4 แต่รันบน FER2025 (ภาพหน้า 75×75) และไล่ปรับพารามิเตอร์ทีละค่า
ผลออกมาเป็นตาราง `parameter | Affected (clean) | Accuracy (clean) | Affected (degraded) | Accuracy (degraded)`
ใช้ sample คงที่ 300 ภาพต่อคลาส (2,100 ภาพ, accuracy คลาดเคลื่อนได้ราว ±2%) เพราะทั้งชุด 1.59 ล้านภาพใช้เวลารันโมเดลราว 7 ชั่วโมงต่อหนึ่งค่าบน CPU

```bash
# โหลดไฟล์ tar ทั้ง 7 ไฟล์ไว้ที่ datasets/FER2025/ ก่อน (ดู datasets/README.md)
python image_processing/fer2025_step0_baseline.py        # สุ่ม sample + baseline (~1-2 นาที)
python image_processing/fer2025_step2_degradation.py     # ต้องรันก่อน step 1, 3, 4 (ใช้ degradation ของ step นี้)
python image_processing/fer2025_step1_resize.py
python image_processing/fer2025_step3_restoration.py     # เขียนค่าที่ดีที่สุดของแต่ละ filter ลง json
python image_processing/fer2025_step4_quality_filter.py  # ใช้ค่าที่ดีที่สุดจาก step 3
```

ทดสอบเร็ว: `FER2025_PER_CLASS=10 python image_processing/fer2025_step0_baseline.py` (และ step อื่นด้วย env เดียวกัน)
แต่ละค่าพารามิเตอร์ใช้เวลาราว 25–40 วินาทีบน CPU รวมทั้งหมดประมาณ 1 ชั่วโมง ผลของโมเดลถูก cache ใน `cache/fer2025/`

## อ่านผลยังไง

- **Δ clip F1 (pp) [95% CI]** คือผลต่างเป็น percentage point ระหว่างเงื่อนไขนั้นกับคอลัมน์ `vs` ถ้ามีเครื่องหมาย `*` แปลว่า CI ไม่คร่อม 0 คือต่างกันอย่างมีนัยสำคัญ
- **recovered** (step 3) คำนวณจาก (restored − degraded) / (clean − degraded) ถ้าได้ 100% แปลว่ากู้คืนได้หมด
- **harm check** (step 3–4) ผลของ filter ตอนใช้กับภาพปกติ ถ้าแย่ลง ห้ามเปิดใช้ตลอดเวลา ต้องใช้ผ่าน quality filter ของ step 4
- **Detection** (step 4) แถว `clean` คือภาพปกติที่ถูกตรวจผิดว่าแย่ (false alarm) ส่วนแถวอื่นควรได้ 100% ในช่องปัญหาของตัวเอง
- **oracle** (step 4) คือผลเมื่อรู้ปัญหาจริงของทุกภาพ ถ้า `filter` ได้เท่ากับ `oracle` แปลว่าตัวตรวจดีแล้ว ส่วนที่ต้องปรับต่อคือตัว filter

## หมายเหตุสำหรับคนทำต่อ

- **รันกับ RAVDESS จริงแล้วแค่นักแสดง 1–4** (208 คลิป) ผลอยู่ใน `results/` ต้องรันครบ 24 คนก่อนใช้เป็นตัวเลขสุดท้าย ที่ตรวจแล้วคือ:
  - `macro_f1` ให้ค่าตรงกับ sklearn
  - output ของโมเดลตรงกับ `evaluate_ravdess.py` ทุกค่า
  - crop แบบ `eval_reference` ใน step 1 ให้ผลตรงกับ baseline ทุกค่าบนข้อมูลจริง
- **Quality filter (step 4):** เกณฑ์มาจากภาพปกติเท่านั้น (`PERCENTILE` = 99) ไม่ใช้ label อารมณ์ ส่วน `FIXES_THAT_HELPED` เลือกจากผล step 3 บนนักแสดง 1–4 ชุดเดียวกัน จึงอาจดูดีเกินจริง ต้องเช็กใหม่บนข้อมูลครบ
- **Cache:** ชื่อไฟล์ cache มาจากชื่อเงื่อนไข ถ้าแก้พารามิเตอร์ของฟังก์ชัน (เช่น `sigma` ของ noise) ต้องเปลี่ยนชื่อเงื่อนไขด้วย หรือลบไฟล์ใน `cache/` ไม่อย่างนั้นจะได้ผลเก่ากลับมา
- **ยังไม่ได้แก้โค้ดของแอป:**
  - ถ้า step 1 ได้ผลดี ให้นำ `antialiased_crop` ไปแทน `crop_face` ใน `emotion/face_crop.py`
  - ถ้าจะใช้ quality filter ในแอป ให้เรียก `measure()` → `QualityFilter.flags()` → `restore()` จาก `step4_quality_filter.py` กับ crop ก่อนส่งเข้าโมเดล (สร้าง `QualityFilter` ครั้งเดียวจากภาพปกติ)
- **จุดอ่อนที่รู้อยู่แล้ว:**
  - gray-world ดันสีผิวไปทางฟ้า เพราะ crop หน้าส่วนใหญ่เป็นผิว ซึ่งไม่ได้มีสีเทา
  - unsharp mask กู้รายละเอียดที่หายไปแล้วไม่ได้
  - denoise (non-local means) ลบรอยย่นที่ใช้แยกอารมณ์ จึงทำให้แย่ลงแม้ใช้เฉพาะภาพที่มี noise
- **การเพิ่มวิธีใหม่:** เขียนฟังก์ชันรูปแบบ `(rgb uint8) -> rgb uint8` แล้วเพิ่มลงใน dict `DEGRADATIONS` (step 2) หรือ `RESTORATIONS` และ `PLAN` (step 3) ถ้าเป็นตัวตรวจคุณภาพใหม่ ให้เพิ่มค่าใน `measure()` และ `QualityFilter.badness()` ของ step 4
