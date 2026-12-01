# วิธี label ทีละขั้น (pilot 5 ใบ)

> กฎฉบับเต็มอยู่ที่ `docs/03-annotation-guidelines.md` · ไฟล์นี้คือขั้นตอนปฏิบัติ
> เวลาที่ใช้โดยประมาณ: ตั้งค่าครั้งแรก 5 นาที · label ใบละ ~22 นาที (วัดจาก pilot)
> ปรับตามคู่มือ v2.0 แล้ว (2026-12-01) · ใช้ `guidelines_version: "2.0"` และ `taxonomy_version: "0.3"` กับใบใหม่

---

## 🔒 กฎ 3 ข้อที่ห้ามพลาด

1. **ห้ามเปิด** `dataset/profiles/eval/` และ `dataset/labels/generated/` — ทั้งในเครื่องและบน GitHub (นั่นคือเฉลย)
2. **label สิ่งที่เอกสารเขียนไว้เท่านั้น** — เห็น Django ห้ามเติม Python ให้เอง
3. **มองไม่เห็นด้วยตา = ไม่มี** — label จากสิ่งที่ตาเห็นบนหน้ากระดาษ ไม่ใช่จากการลากคลุมหรือค้นข้อความใน PDF

---

## ขั้นที่ 0 — เตรียม (ทำครั้งเดียว)

1. เปิด **VS Code**
2. เมนู **File → Open Folder…** → เลือก `C:\HR-Project` → กด **Select Folder**
   (ถ้าถามว่า "Do you trust the authors" ให้กด **Yes, I trust the authors**)
3. แถบซ้ายจะเห็นรายการไฟล์ — โฟลเดอร์เฉลยถูกซ่อนไว้ให้แล้ว
4. เปิดไฟล์ 2 ไฟล์นี้ค้างไว้เป็นแท็บ:
   - `dataset/taxonomy/skill-ids.md` — รายการ id ทักษะ
   - `docs/03-annotation-guidelines.md` — ไปที่ §4.3 **ตารางตัดสิน** (ใช้บ่อยที่สุด)

## ขั้นที่ 1 — เลือก 5 ใบแบบสุ่ม

จาก `E-001` ถึง `E-008` เลือก 5 ใบ **ไม่ต้องเรียงตามเลข** (เช่น ทอยลูกเต๋า หรือเขียนเลขใส่กระดาษแล้วจับ)
จดลำดับที่จะทำไว้

## ขั้นที่ 2 — ทำทีละใบ (ทำซ้ำ 5 รอบ)

### 2.1 เปิดไฟล์
- **PDF:** ใน File Explorer ของ Windows ไปที่ `C:\HR-Project\dataset\pdf\eval\` → ดับเบิลคลิก `E-00X.pdf` (จะเปิดใน Edge)
- **ไฟล์ label:** ใน VS Code เปิด `dataset/labels/resumes/E-00X.yaml`
- วางสองหน้าต่างซ้าย–ขวา (กด `Windows + ←` และ `Windows + →`)
- **เริ่มจับเวลา** (นาฬิกามือถือก็ได้)

### 2.2 รอบที่ 1 — อ่านแล้วจดด้วยคำของคุณเอง
อ่าน PDF ทั้งหน้า แล้วพิมพ์ทักษะที่เห็นลงใต้ `round1_notes:` **ยังไม่ต้องเปิด skill-ids.md**

```yaml
round1_notes: |
  - Python (อยู่ในประสบการณ์ทำงาน)
  - SQL (อยู่แค่ในรายการทักษะ)
  - "R" ตัวเดียว ไม่แน่ใจ
```

ทำไมต้องจดเองก่อน: ถ้าเปิดรายการ id ก่อน สายตาจะมองหาแต่คำที่อยู่ในรายการ
แล้วทักษะที่รายการไม่มีจะถูกมองข้าม

### 2.3 รอบที่ 2 — แปลงเป็น id
เปิด `skill-ids.md` แล้วกด `Ctrl+F` ค้นทีละคำที่จดไว้ แล้วใส่ลงช่องที่ถูก
**คำที่ค้นอาจอยู่ในคอลัมน์ที่ 3 (คำอื่นที่หมายถึงตัวเดียวกัน)** เช่น "Data Structures" → `algorithms` · "GitHub" → `git`
ห้ามตั้ง id เอง — ถ้า id ไม่มีในไฟล์ ให้ใส่ `oov`

| เจออะไร | ใส่ช่องไหน | ตัวอย่าง |
|---|---|---|
| ทักษะที่เอกสารระบุชัด | `skills_stated` | `skills_stated: [python, sql, docker]` |
| ในนั้น ตัวที่**ไม่มีร่องรอยใช้งาน**ในประสบการณ์/โปรเจค (อยู่แค่ในหัวข้อ Skills หรือ About) | `skills_listed_only` (ต้องอยู่ใน `skills_stated` ด้วย) | `skills_listed_only: [sql]` |
| ไม่แน่ใจว่าคำนี้เป็นทักษะไหม แต่**มี id** | มี id = เป็นทักษะ → ใช้ตาราง §4.3 ตัดสินว่า stated ไหม | `R` ในหัวข้อ Skills → `stated` |
| ไม่แน่ใจว่า**ผู้สมัครมีจริงไหม** (คำกำกวม) | `skills_uncertain` + เหตุผล | ดูด้านล่าง |
| หาใน skill-ids.md ไม่เจอ (แน่ใจหรือไม่ว่าเป็นทักษะก็ตาม) | `oov` · ถ้าไม่แน่ใจใส่ `unsure: true` | ดูด้านล่าง |
| "อยากเรียนรู้ X" · "สนใจ X" · "ไม่เคยใช้ X" | **ไม่ใส่ที่ไหนเลย** (จดใน `notes` ได้) | — |

เขียนแบบหลายบรรทัด (ย่อหน้า 2 ช่องว่าง ห้ามใช้ Tab):
```yaml
skills_uncertain:
  - {id: r_lang, reason: "เขียน R ตัวเดียวในหัวข้อ Skills"}
oov:
  - {text: "Streamlit", note: "ไม่มีในรายการ"}
  - {text: "cron", unsure: true, note: "ไม่แน่ใจว่านับเป็นทักษะ"}
```

### 2.4 กรอกส่วนอื่น
```yaml
contact:
  name: "ชื่อตามที่เห็นบนหัวกระดาษ"
  email: "อีเมลตามที่เห็น"
  phone: "เบอร์ตามที่เห็น"

education:
  - {degree: bachelor, field: "Computer Science", institution: "Example University", end_year: 2024, expected: false}

experience:
  - {title: "Backend Developer", employer: "Acme Example Co", start: "2023-06", end: null, current: true}
  - {title: "Intern", employer: "Other Example Ltd", start: "2022-06", end: "2022-12", current: false}

projects:
  - {name: "ชื่อโปรเจค", skills: [python, sql]}

not_found: [certifications, languages]   # หัวข้อที่อ่านแล้วไม่มีในเอกสาร
```
- `degree` ต้องเป็นหนึ่งใน: `high_school` `vocational` `bachelor` `master` `phd`
- วันที่ใช้ `"ปปปป-ดด"` · ยังทำอยู่ (Present) → `end: null` และ `current: true` · มีวันจบ → `current: false`
- เห็นคำว่า "expected" ในบรรทัดปริญญา → `expected: true` และใส่ปีที่จะจบ
- ไม่มีข้อมูล → ใส่ `null` **ห้ามเดา**
- 🔴 **ทวนวันที่ทุกตัวกับ PDF อีกรอบ** — ใน pilot ผิด 3 จาก 16 วันที่ เพราะคัดลอกจากบรรทัดข้าง ๆ

### 2.5 ปิดงานใบนั้น
```yaml
status: done
annotator: "ชื่อเล่นของคุณ"
annotated_at: "2026-11-25"
minutes_spent: 14
notes: "ลังเลเรื่อง ... เพราะคู่มือไม่ได้บอกว่า ..."
```
กด `Ctrl+S` บันทึก

## ขั้นที่ 3 — ตรวจรูปแบบ (ทำหลังเสร็จแต่ละใบ)

ใน VS Code เปิด Terminal: เมนู **Terminal → New Terminal** แล้วพิมพ์:

```powershell
.\.venv\Scripts\python.exe -I -X utf8 tools\check_dataset.py
```

- ดูบรรทัด `human labels marked done are well-formed` — ต้องเป็น `[PASS]`
- ถ้า `[FAIL]` จะบอกว่าไฟล์ไหน ช่องไหนผิด (เช่น สะกด id ผิด) แก้แล้วรันใหม่
- ตัวตรวจนี้**ตรวจแค่รูปแบบ ไม่เทียบกับเฉลย** — รันได้ตลอดโดยไม่เสีย blind

## ขั้นที่ 4 — พักเป็นระยะ

ทำติดกันไม่เกิน **45 นาที** แล้วพัก — ความล้าทำให้คุณภาพ label ตก

## ขั้นที่ 5 — เสร็จ 5 ใบแล้วบอกผม

ส่งมาว่า:
1. ใช้กี่นาทีต่อใบ (ดูได้จาก `minutes_spent`)
2. จุดที่ลังเล หรือคู่มือไม่ได้บอก (ดูจาก `notes`)
3. ทักษะที่ต้องใส่ `oov` เพราะรายการไม่มี

แล้วเราจะเทียบกับเฉลยและแก้คู่มือเป็น v2 ด้วยกัน
