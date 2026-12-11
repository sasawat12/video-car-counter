# video-car-counter

โปรแกรมตรวจจับและนับจำนวนยานพาหนะข้ามเส้นเสมือน (**Virtual Line Vehicle Counter**) จากไฟล์วิดีโอจราจร ด้วยโมเดล **`YOLOv8n`** และ **`OpenCV`** (รันบน CPU โน้ตบุ๊คได้ลื่นไหล) พร้อมส่งออกรายงานสรุปยอดรถแยกตามประเภทรายนาทีเป็นไฟล์ **CSV (`utf-8-sig`)**

---

## กระบวนการประมวลผล (Computer Vision & Data Pipeline)

```mermaid
flowchart LR
    Video["ไฟล์วิดีโอจราจร (.mp4)"] --> Resize["ปรับขนาดเฟรมให้เหมาะกับ CPU"]
    Resize --> Detect["Vehicle Detector (YOLOv8n / HSV Contour)"]
    Detect --> Track["Centroid Tracking & Majority Class Voting"]
    Track --> Line["ตรวจการตัดเส้นเสมือน (Virtual Line Crossing)"]
    Line --> Output["หน้าจอ Live OpenCV HUD & สรุปยอดรายนาที (.csv)"]
```

---

## ฟีเจอร์หลัก (Key Features)

1. **ระบบตรวจจับยานพาหนะ 2 โหมด (`src/detector.py`):**
   - **AI Deep Learning Mode (`--mode yolo`):** ใช้โมเดล **`YOLOv8n` (`yolov8n.pt`)** กรองเฉพาะคลาสยานพาหนะบนถนน 4 ชนิด (`car`, `motorcycle`, `bus`, `truck`) ปรับจูนให้รันบน CPU ได้โดยไม่ต้องพึ่งการ์ดจอแยก
   - **Synthetic Demo Mode (`--mode demo`):** ใช้เทคนิค **Digital Image Processing** (`HSV Color Mask` + `Morphological Closing` + `Contours`) สำหรับตรวจสอบความแม่นยำเทียบกับค่าคำตอบจริง (Ground Truth)
2. **ระบบติดตามวัตถุและนับข้ามเส้นเสมือน (`src/line_counter.py`):**
   - ติดตามจุดกึ่งกลางรถข้ามเฟรมแบบ **Greedy Closest-Pair Centroid Tracking** พร้อมระบบโหวตคลาสเสียงข้างมาก (**Majority Class Voting**) เพื่อลดอาการคลาสแกว่งระหว่างเฟรม
   - ตรวจจับการตัดผ่านเส้นเสมือน (**Virtual Line Crossing**) รองรับทั้งรถวิ่งขึ้นและวิ่งลง พร้อมชุดบันทึก `counted_ids` ป้องกันการนับรถคันเดิมซ้ำ 100%
3. **สรุปยอดรายนาทีเป็นไฟล์ CSV & แสดงผลสด (`main.py`):**
   - คำนวณช่วงเวลารายนาทีจากเวลาจริงของเฟรมวิดีโอ (`frame_idx / fps`) ทำให้ยอดรายนาทีแม่นยำไม่ขึ้นกับความเร็ว CPU
   - แสดงกรอบตรวจจับ รหัสประจำคัน (`#ID`) เส้นเสมือนกะพริบสีเขียวเมื่อรถตัดผ่าน และแถบสรุปยอดสดบนหน้าจอ `OpenCV`
   - ส่งออกตารางสรุปรายนาทีด้วย `Pandas` เป็นไฟล์ `.csv` เข้ารหัส `utf-8-sig` เปิดใน Microsoft Excel ได้ทันที
4. **สคริปต์สร้างวิดีโอจำลองพร้อม Ground Truth (`scripts/generate_demo_video.py`):**
   - สร้างวิดีโอถนน 3 เลน ความยาว 70 วินาที (ครอบคลุมนาทีที่ 1 และนาทีที่ 2 รวม 12 คัน) เพื่อทดสอบความถูกต้องของสมการนับข้ามเส้นได้ทันทีหลังโคลนโปรเจกต์

---

## เทคโนโลยีที่ใช้ (Tech Stack)

- **Language:** Python 3.11+
- **Computer Vision & Image Processing:** `OpenCV` (`opencv-python`)
- **Object Detection AI:** `Ultralytics YOLOv8` (`yolov8n.pt` บน PyTorch CPU)
- **Data Aggregation & CSV Export:** `Pandas`

---

## โครงสร้างโปรเจกต์ (Project Structure)

```text
video-car-counter/
├── data/                       # โฟลเดอร์วางไฟล์วิดีโอทดสอบ (.mp4 ถูกยกเว้นใน .gitignore)
├── outputs/                    # โฟลเดอร์เก็บไฟล์รายงานสรุปยอดรายนาที (.csv)
├── scripts/
│   └── generate_demo_video.py  # สคริปต์สร้างวิดีโอจำลอง 70 วินาที (Ground Truth = 12 คัน)
├── src/
│   ├── __init__.py
│   ├── detector.py             # โมดูลตรวจจับยานพาหนะ (YOLOv8n และ HSV Contour)
│   └── line_counter.py         # โมดูลติดตามจุดกึ่งกลางรถ นับข้ามเส้นเสมือน และสรุปยอดรายนาที
├── main.py                     # โปรแกรมหลักสำหรับรันตรวจจับ แสดงหน้าจอ HUD และบันทึก CSV
├── requirements.txt            # รายการไลบรารีและเวอร์ชันที่ใช้
├── .gitignore
└── README.md
```

---

## วิธีติดตั้งและรันโปรเจกต์ (Installation & Usage)

### 1. โคลนโปรเจกต์และสร้าง Virtual Environment (`.venv`)
```bash
git clone https://github.com/katharsis001/video-car-counter.git
cd video-car-counter
python -m venv .venv
```

### 2. ติดตั้งไลบรารีจาก `requirements.txt`
- **บน Windows (Git Bash):**
  ```bash
  .venv/Scripts/pip install -r requirements.txt
  ```
- **บน Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\pip install -r requirements.txt
  ```

### 3. กรณีที่ 1: ทดสอบความแม่นยำทันทีด้วยวิดีโอจำลอง (ไม่ต้องดาวน์โหลดไฟล์ภายนอก)
- **บน Windows (Git Bash):**
  ```bash
  .venv/Scripts/python scripts/generate_demo_video.py
  .venv/Scripts/python main.py
  ```
- **บน Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\python scripts\generate_demo_video.py
  .\.venv\Scripts\python main.py
  ```
โปรแกรมจะนับรถได้ตรงกับ Ground Truth 100% (นาทีที่ 1 = 8 คัน, นาทีที่ 2 = 4 คัน, รวม 12 คัน) และบันทึกผลลง `outputs/minute_summary.csv`

### 4. กรณีที่ 2: รันตรวจจับวิดีโอจราจรจริงด้วยโมเดล `YOLOv8n`
นำไฟล์วิดีโอจราจร `.mp4` มาวางไว้ในโฟลเดอร์ `data/` (เช่น `data/sample_traffic.mp4`) แล้วรันคำสั่ง:
- **บน Windows (Git Bash):**
  ```bash
  .venv/Scripts/python main.py --video data/sample_traffic.mp4 --mode yolo --output-csv outputs/real_traffic_summary.csv
  ```
- **บน Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\python main.py --video data\sample_traffic.mp4 --mode yolo --output-csv outputs\real_traffic_summary.csv
  ```
*(ในการรันครั้งแรก ระบบจะดาวน์โหลดไฟล์น้ำหนักโมเดล `yolov8n.pt` ขนาดประมาณ 6.5 MB โดยอัตโนมัติ และสามารถกดปุ่ม `q` บนหน้าต่างวิดีโอเพื่อหยุดประมวลผลก่อนจบได้ทุกเมื่อ)*

### ตัวเลือกคำสั่งเพิ่มเติม (CLI Options)
| ตัวเลือก | ค่าเริ่มต้น | คำอธิบาย |
| :--- | :---: | :--- |
| `--video` | `data/demo_traffic.mp4` | ที่อยู่ไฟล์วิดีโอที่ต้องการนำมานับรถ |
| `--mode` | `auto` | โหมดตรวจจับ (`yolo`, `demo`, หรือ `auto`) |
| `--line-ratio` | `0.65` | ตำแหน่งความสูงของเส้นเสมือน (`0.1` – `0.9` ของความสูงภาพ) |
| `--conf` | `0.35` | ค่าความมั่นใจขั้นต่ำของโมเดล `YOLOv8n` |
| `--max-width` | `960` | ความกว้างสูงสุดของเฟรมภาพเพื่อความลื่นไหลบน CPU |
| `--output-csv` | `outputs/minute_summary.csv` | ที่อยู่ไฟล์ CSV สรุปยอดรายนาที |
| `--no-display` | `False` | ประมวลผลแบบเต็มความเร็วโดยไม่เปิดหน้าต่างวิดีโอ |

---

## ที่มาของข้อมูล ลิขสิทธิ์ และหลักจริยธรรม (Data Provenance, License & Ethics)

1. **วิดีโอจราจรสาธารณะที่ใช้ทดสอบโมเดล `YOLOv8n`:**
   - **แหล่งที่มา:** Pixabay Free Stock Video — รหัสวิดีโอ **`132849`** ([ดูหน้าต้นฉบับบน Pixabay](https://pixabay.com/videos/id-132849/))
   - **สัญญาอนุญาตสื่อ:** ใช้งานฟรีภายใต้ **[Pixabay Content License](https://pixabay.com/service/license-summary/)** ซึ่งอนุญาตให้นำไปใช้เพื่อการศึกษา การวิจัย และการพัฒนาซอฟต์แวร์ได้โดยไม่ละเมิดลิขสิทธิ์ (ทั้งนี้ไม่ได้อัปโหลดไฟล์ `.mp4` ต้นฉบับซ้ำขึ้นบน Git Repository เพื่อรักษาขนาด Repo และเคารพเงื่อนไขการไม่แจกจ่ายไฟล์สื่อดิบซ้ำ)
2. **วิดีโอจำลอง (`demo_traffic.mp4`):**
   - สังเคราะห์ขึ้นเอง 100% ด้วยโค้ด `OpenCV` (`scripts/generate_demo_video.py`) เพื่อใช้ตรวจสอบความถูกต้องทางคณิตศาสตร์ของระบบนับข้ามเส้น
3. **จริยธรรมปัญญาประดิษฐ์และความเป็นส่วนตัว (AI Ethics & Privacy):**
   - โปรแกรมนี้ประมวลผลเฉพาะกรอบตำแหน่งของยานพาหนะเพื่อสรุปสถิติปริมาณจราจรรายนาทีเท่านั้น **ไม่มีการตรวจจับ อ่าน บันทึก หรือจัดเก็บหมายเลขป้ายทะเบียนรถ ใบหน้าบุคคล หรือข้อมูลส่วนบุคคล (Personal Data / PII)** ใดๆ ทั้งสิ้น

---

## สัญญาอนุญาตโค้ด (Code License)

เผยแพร่ภายใต้สัญญาอนุญาต **MIT License** เพื่อการศึกษาและพัฒนาพอร์ตโฟลิโอ