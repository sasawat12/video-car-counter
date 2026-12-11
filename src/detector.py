from pathlib import Path
from typing import List
import cv2
import numpy as np
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = str(BASE_DIR / "yolov8n.pt")

# รหัสคลาสยานพาหนะมาตรฐานบนถนนจากชุดข้อมูล COCO ของ YOLO
COCO_VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


class YoloVehicleDetector:
    """ตรวจจับยานพาหนะจากวิดีโอถนนจริงด้วยโมเดล YOLOv8n (รันบน CPU)"""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        conf_threshold: float = 0.35,
    ) -> None:
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self._target_class_ids = list(COCO_VEHICLE_CLASSES.keys())

    def detect(self, frame: np.ndarray) -> List[dict]:
        results = self.model.predict(
            frame,
            classes=self._target_class_ids,
            conf=self.conf_threshold,
            device="cpu",
            imgsz=640,
            verbose=False,
        )
        detections: List[dict] = []
        boxes = results[0].boxes
        if boxes is None:
            return detections

        for box in boxes:
            cls_id = int(box.cls[0].item())
            class_name = COCO_VEHICLE_CLASSES.get(cls_id)
            if class_name is None:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0].item())
            detections.append(
                {
                    "bbox": (x1, y1, x2, y2),
                    "class_name": class_name,
                    "confidence": conf,
                }
            )
        return detections


class DemoShapeDetector:
    """ตรวจจับรูปทรงรถในวิดีโอจำลอง (demo_traffic.mp4) ด้วย HSV Color Mask + Contours"""

    def __init__(self) -> None:
        self._kernel = np.ones((5, 5), dtype=np.uint8)
        self._color_rules = [
            {
                "class_name": "car",
                "lower": np.array([90, 100, 100], dtype=np.uint8),
                "upper": np.array([130, 255, 255], dtype=np.uint8),
                "min_area": 1200,
            },
            {
                "class_name": "motorcycle",
                "lower": np.array([10, 100, 120], dtype=np.uint8),
                "upper": np.array([38, 255, 255], dtype=np.uint8),
                "min_area": 400,
            },
        ]

    def detect(self, frame: np.ndarray) -> List[dict]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        detections: List[dict] = []

        for rule in self._color_rules:
            mask = cv2.inRange(hsv, rule["lower"], rule["upper"])
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for cnt in contours:
                if cv2.contourArea(cnt) < rule["min_area"]:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                detections.append(
                    {
                        "bbox": (x, y, x + w, y + h),
                        "class_name": rule["class_name"],
                        "confidence": 1.0,
                    }
                )
        return detections


def create_detector(
    mode: str = "yolo",
    model_path: str = DEFAULT_MODEL_PATH,
    conf_threshold: float = 0.35,
):
    """เลือกสร้างตัวตรวจจับตามโหมดที่ใช้งาน ('yolo' สำหรับวิดีโอจริง, 'demo' สำหรับวิดีโอจำลอง)"""
    if mode == "demo":
        return DemoShapeDetector()
    if mode == "yolo":
        return YoloVehicleDetector(
            model_path=model_path, conf_threshold=conf_threshold
        )
    raise ValueError(f"ไม่รองรับโหมด '{mode}' (เลือกได้เฉพาะ 'yolo' หรือ 'demo')")


if __name__ == "__main__":
    demo_video = BASE_DIR / "data" / "demo_traffic.mp4"
    cap = cv2.VideoCapture(str(demo_video))
    if not cap.isOpened():
        raise FileNotFoundError(f"ไม่พบไฟล์วิดีโอจำลอง: {demo_video}")

    demo_detector = create_detector("demo")
    for test_frame_idx in (90, 180):
        cap.set(cv2.CAP_PROP_POS_FRAMES, test_frame_idx)
        ok, test_frame = cap.read()
        if ok:
            found = demo_detector.detect(test_frame)
            print(f"[Demo Mode] เฟรมที่ {test_frame_idx}: ตรวจพบ {found}")

    yolo_detector = create_detector("yolo")
    yolo_out = yolo_detector.detect(test_frame)
    print(f"[YOLO Mode] ทดสอบรัน YOLOv8n บน CPU สำเร็จ (ผลตรวจบนภาพจำลอง: {len(yolo_out)} รายการ)")
    cap.release()