from pathlib import Path
import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PATH = BASE_DIR / "data" / "demo_traffic.mp4"

WIDTH, HEIGHT = 640, 480
FPS = 20
DURATION_SEC = 70  # 70 วินาที (ทดสอบการตัดยอดสรุปรายนาทีทั้งนาทีที่ 1 และนาทีที่ 2)

# ตารางปล่อยรถที่รู้คำตอบจริง (Ground Truth = 12 คัน)
VEHICLE_SCHEDULE = [
    # --- นาทีที่ 1 (00:00 - 00:59): car = 5, motorcycle = 3 (รวม 8 คัน) ---
    {"spawn_sec": 2.0, "lane_x": 173, "vtype": "car", "speed": 5.0},
    {"spawn_sec": 7.0, "lane_x": 320, "vtype": "motorcycle", "speed": 6.0},
    {"spawn_sec": 13.0, "lane_x": 466, "vtype": "car", "speed": 5.0},
    {"spawn_sec": 20.0, "lane_x": 173, "vtype": "car", "speed": 4.5},
    {"spawn_sec": 27.0, "lane_x": 466, "vtype": "motorcycle", "speed": 6.0},
    {"spawn_sec": 34.0, "lane_x": 320, "vtype": "car", "speed": 5.0},
    {"spawn_sec": 42.0, "lane_x": 173, "vtype": "motorcycle", "speed": 5.5},
    {"spawn_sec": 49.0, "lane_x": 466, "vtype": "car", "speed": 5.0},
    # --- นาทีที่ 2 (01:00 - 01:10): car = 2, motorcycle = 2 (รวม 4 คัน) ---
    {"spawn_sec": 60.0, "lane_x": 173, "vtype": "car", "speed": 6.0},
    {"spawn_sec": 61.2, "lane_x": 466, "vtype": "motorcycle", "speed": 6.5},
    {"spawn_sec": 63.0, "lane_x": 320, "vtype": "car", "speed": 6.0},
    {"spawn_sec": 64.5, "lane_x": 173, "vtype": "motorcycle", "speed": 6.5},
]


def build_road_background() -> np.ndarray:
    """วาดพื้นหลังถนน 3 เลน (สร้างครั้งเดียวแล้วสำเนาใช้ในแต่ละเฟรมเพื่อความเร็ว)"""
    bg = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    # ไหล่ทางสีเขียวทั้งสองฝั่ง
    bg[:, :] = (50, 95, 50)
    # พื้นถนนยางมะตอยสีเทาเข้ม (x = 100 ถึง 540)
    bg[:, 100:540] = (60, 60, 60)
    # เส้นขอบถนนทึบซ้าย-ขวา
    cv2.line(bg, (100, 0), (100, HEIGHT), (210, 210, 210), 3)
    cv2.line(bg, (540, 0), (540, HEIGHT), (210, 210, 210), 3)
    # เส้นประแบ่ง 3 เลน
    for lane_div_x in (247, 393):
        for y in range(0, HEIGHT, 40):
            cv2.line(bg, (lane_div_x, y), (lane_div_x, y + 20), (200, 200, 200), 2)
    return bg


def draw_vehicle(frame: np.ndarray, cx: int, cy: int, vtype: str) -> None:
    """วาดรูปทรงยานพาหนะจำลอง (รถยนต์สีน้ำเงินขนาดใหญ่ / มอเตอร์ไซค์สีส้มขนาดเล็ก)"""
    if vtype == "car":
        half_w, half_h = 24, 39
        body_color = (230, 120, 20)   # BGR: น้ำเงินเข้ม
        roof_color = (245, 175, 70)   # BGR: ฟ้าน้ำเงินโทนเดียวกัน
    else:
        half_w, half_h = 12, 23
        body_color = (15, 175, 245)   # BGR: ส้มเหลือง
        roof_color = (30, 210, 255)   # BGR: เหลืองสว่างโทนเดียวกัน

    x1, y1 = cx - half_w, cy - half_h
    x2, y2 = cx + half_w, cy + half_h
    if y2 < 0 or y1 >= HEIGHT:
        return

    cv2.rectangle(frame, (x1, y1), (x2, y2), body_color, -1)
    cv2.rectangle(frame, (x1 + 5, y1 + 10), (x2 - 5, y2 - 10), roof_color, -1)


def generate_video() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUTPUT_PATH), fourcc, FPS, (WIDTH, HEIGHT))

    if not writer.isOpened():
        raise RuntimeError(f"ไม่สามารถสร้างไฟล์วิดีโอได้ที่: {OUTPUT_PATH}")

    road_bg = build_road_background()
    total_frames = DURATION_SEC * FPS

    for frame_idx in range(total_frames):
        frame = road_bg.copy()
        for item in VEHICLE_SCHEDULE:
            spawn_frame = int(item["spawn_sec"] * FPS)
            if frame_idx >= spawn_frame:
                elapsed_frames = frame_idx - spawn_frame
                cy = int(-45 + elapsed_frames * item["speed"])
                if -90 <= cy <= HEIGHT + 90:
                    draw_vehicle(frame, item["lane_x"], cy, item["vtype"])
        writer.write(frame)

    writer.release()
    size_mb = OUTPUT_PATH.stat().st_size / (1024 * 1024)
    print(f"สร้างวิดีโอจำลองสำเร็จ: {OUTPUT_PATH} ({size_mb:.2f} MB)")
    print(f"ความละเอียด: {WIDTH}x{HEIGHT} | {FPS} FPS | ความยาว: {DURATION_SEC} วินาที ({total_frames} เฟรม)")
    print("คำตอบจริง (Ground Truth):")
    print("  - นาทีที่ 1 (00:00-00:59): car=5, motorcycle=3 (รวม 8 คัน)")
    print("  - นาทีที่ 2 (01:00-01:10): car=2, motorcycle=2 (รวม 4 คัน)")
    print("  - รวมทั้งหมด: car=7, motorcycle=5 (รวม 12 คัน)")


if __name__ == "__main__":
    generate_video()