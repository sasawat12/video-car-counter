import argparse
from pathlib import Path
import cv2
import numpy as np

from src.detector import create_detector
from src.line_counter import LineCounter

BASE_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="โปรแกรมตรวจจับและนับจำนวนรถข้ามเส้นเสมือน (Virtual Line) พร้อมสรุปยอดรายนาทีเป็น CSV"
    )
    parser.add_argument(
        "--video",
        type=str,
        default=str(BASE_DIR / "data" / "demo_traffic.mp4"),
        help="ที่อยู่ไฟล์วิดีโอจราจร (.mp4)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("auto", "yolo", "demo"),
        default="auto",
        help="โหมดตรวจจับ: 'yolo' (วิดีโอถนนจริง), 'demo' (วิดีโอจำลอง), หรือ 'auto'",
    )
    parser.add_argument(
        "--line-ratio",
        type=float,
        default=0.65,
        help="ตำแหน่งเส้นเสมือนตามแนวตั้ง (0.1 - 0.9 ของความสูงภาพ, ค่าเริ่มต้น 0.65)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="ค่าความมั่นใจขั้นต่ำของโมเดล YOLOv8n (ค่าเริ่มต้น 0.35)",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=960,
        help="ย่อความกว้างเฟรมสูงสุดเพื่อให้แสดงผลพอดีหน้าจอและรันบน CPU ได้ลื่น",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=str(BASE_DIR / "outputs" / "minute_summary.csv"),
        help="ที่อยู่ไฟล์ CSV สำหรับบันทึกยอดสรุปรายนาที",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="รันประมวลผลแบบไม่เปิดหน้าต่างแสดงภาพวิดีโอ",
    )
    return parser.parse_args()


def resize_if_needed(frame: np.ndarray, max_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / float(w)
    new_h = int(h * scale)
    return cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)


def format_mmss(seconds: float) -> str:
    total_sec = max(0, int(seconds))
    mins, secs = divmod(total_sec, 60)
    return f"{mins:02d}:{secs:02d}"


def draw_overlay(
    frame: np.ndarray,
    tracked_objects: list[dict],
    counter: LineCounter,
    mode_label: str,
    timestamp_sec: float,
    flash_active: bool,
) -> np.ndarray:
    vis = frame.copy()
    _, w = vis.shape[:2]

    # 1. วาดเส้นเสมือน (กะพริบเป็นสีเขียวสว่างเมื่อมีรถตัดผ่าน)
    line_color = (0, 255, 0) if flash_active else (0, 215, 255)
    line_thickness = 4 if flash_active else 2
    cv2.line(vis, (0, counter.line_y), (w, counter.line_y), line_color, line_thickness)
    cv2.putText(
        vis,
        "Virtual Line",
        (12, max(85, counter.line_y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        line_color,
        2,
    )

    # 2. วาดกรอบรถ จุดกึ่งกลาง และป้ายรหัส ID
    for obj in tracked_objects:
        x1, y1, x2, y2 = obj["bbox"]
        cx, cy = obj["centroid"]
        is_counted = obj["counted"]
        box_color = (60, 220, 60) if is_counted else (255, 190, 0)

        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
        cv2.circle(vis, (cx, cy), 4, (0, 255, 0) if is_counted else (0, 0, 255), -1)

        label = f"#{obj['id']} {obj['class_name']}"
        cv2.putText(
            vis,
            label,
            (x1, max(80, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            box_color,
            2,
        )

    # 3. แถบสรุปยอดสดด้านบนหน้าจอ (HUD Banner)
    banner = vis.copy()
    cv2.rectangle(banner, (0, 0), (w, 68), (25, 25, 25), -1)
    cv2.addWeighted(banner, 0.75, vis, 0.25, 0, vis)

    minute_idx = int(timestamp_sec // 60) + 1
    counts = counter.total_counts
    grand_total = sum(counts.values())

    info_line = (
        f"Mode: {mode_label.upper()} | Video Time: {format_mmss(timestamp_sec)} "
        f"(Min {minute_idx}) | Press 'q' to quit"
    )
    count_line = (
        f"Total: {grand_total} | Car: {counts['car']} | "
        f"Motorcycle: {counts['motorcycle']} | Bus: {counts['bus']} | Truck: {counts['truck']}"
    )

    cv2.putText(vis, info_line, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)
    cv2.putText(vis, count_line, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (80, 255, 120), 2)
    return vis


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์วิดีโอที่ระบุ: {video_path}")

    if not (0.1 <= args.line_ratio <= 0.9):
        raise ValueError("--line-ratio ต้องอยู่ระหว่าง 0.1 ถึง 0.9")

    selected_mode = args.mode
    if selected_mode == "auto":
        selected_mode = "demo" if video_path.name == "demo_traffic.mp4" else "yolo"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"ไม่สามารถเปิดอ่านไฟล์วิดีโอได้: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    ok, first_frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("ไฟล์วิดีโอว่างเปล่าหรืออ่านเฟรมแรกไม่ได้")

    frame = resize_if_needed(first_frame, args.max_width)
    frame_h, frame_w = frame.shape[:2]
    line_y = int(frame_h * args.line_ratio)
    max_track_dist = max(85.0, frame_w * 0.12)

    detector = create_detector(mode=selected_mode, conf_threshold=args.conf)
    counter = LineCounter(line_y=line_y, max_distance=max_track_dist)

    print(f"เริ่มประมวลผลวิดีโอ: {video_path.name}")
    print(
        f"โหมดตรวจจับ: {selected_mode.upper()} | ขนาดเฟรม: {frame_w}x{frame_h} | "
        f"FPS: {fps:.2f} | เส้นเสมือน y={line_y}"
    )

    frame_idx = 0
    flash_frames = 0
    window_name = "Video Car Counter (Press 'q' to stop)"

    while True:
        timestamp_sec = frame_idx / fps
        detections = detector.detect(frame)
        tracked_objects, crossed = counter.update(detections, timestamp_sec=timestamp_sec)
        if crossed > 0:
            flash_frames = 6

        if not args.no_display:
            vis = draw_overlay(
                frame=frame,
                tracked_objects=tracked_objects,
                counter=counter,
                mode_label=selected_mode,
                timestamp_sec=timestamp_sec,
                flash_active=flash_frames > 0,
            )
            cv2.imshow(window_name, vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("หยุดการแสดงผลก่อนจบวิดีโอ — กำลังสรุปยอดเท่าที่ประมวลผลแล้ว...")
                frame_idx += 1
                break

        if flash_frames > 0:
            flash_frames -= 1
        frame_idx += 1

        ok, raw_frame = cap.read()
        if not ok:
            break
        frame = resize_if_needed(raw_frame, args.max_width)

    cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    processed_duration_sec = frame_idx / fps
    summary_df = counter.build_minute_summary_df(total_duration_sec=processed_duration_sec)

    output_csv_path = Path(args.output_csv)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(output_csv_path, index=False, encoding="utf-8-sig")

    print("\n=== สรุปยอดรถสะสมทั้งหมด ===")
    for vtype, total in counter.total_counts.items():
        print(f"  - {vtype:12s}: {total} คัน")
    print(f"  รวมทั้งสิ้น   : {sum(counter.total_counts.values())} คัน")

    print("\n=== ตารางสรุปยอดรายนาที ===")
    print(summary_df.to_string(index=False))
    print(f"\nบันทึกไฟล์ CSV เรียบร้อยที่: {output_csv_path}")


if __name__ == "__main__":
    main()