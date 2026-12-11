from collections import Counter, defaultdict
import math
from typing import Dict, List, Tuple
import pandas as pd

VEHICLE_TYPES = ("car", "motorcycle", "bus", "truck")


class LineCounter:
    """ติดตามตำแหน่งจุดกึ่งกลางรถ (Centroid Tracking) และนับเมื่อตัดผ่านเส้นเสมือน (Virtual Line)"""

    def __init__(
        self,
        line_y: int,
        max_distance: float = 90.0,
        max_disappeared: int = 12,
    ) -> None:
        self.line_y = line_y
        self.max_distance = max_distance
        self.max_disappeared = max_disappeared

        self._next_id = 1
        self._tracks: Dict[int, dict] = {}
        self.counted_ids: set[int] = set()

        self.total_counts: Dict[str, int] = {v: 0 for v in VEHICLE_TYPES}
        self.minute_counts: Dict[int, Dict[str, int]] = defaultdict(
            lambda: {v: 0 for v in VEHICLE_TYPES}
        )

    def _register(self, centroid: Tuple[int, int], class_name: str) -> int:
        track_id = self._next_id
        self._next_id += 1
        self._tracks[track_id] = {
            "centroid": centroid,
            "disappeared": 0,
            "class_votes": Counter({class_name: 1}),
        }
        return track_id

    def update(
        self, detections: List[dict], timestamp_sec: float
    ) -> Tuple[List[dict], int]:
        """อัปเดตตำแหน่งวัตถุในเฟรมปัจจุบัน ตรวจการตัดเส้นเสมือน และคืนรายการวัตถุที่ติดตามอยู่"""
        crossed_this_frame = 0

        if not detections:
            for track_id in list(self._tracks.keys()):
                self._tracks[track_id]["disappeared"] += 1
                if self._tracks[track_id]["disappeared"] > self.max_disappeared:
                    del self._tracks[track_id]
            return [], 0

        det_centroids: List[Tuple[int, int]] = []
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            det_centroids.append(((x1 + x2) // 2, (y1 + y2) // 2))

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        det_to_track: Dict[int, int] = {}

        # คำนวณระยะห่างทุกคู่ที่เป็นไปได้ แล้วจับคู่จากระยะใกล้สุดก่อน (Greedy Closest-Pair)
        candidate_pairs: List[Tuple[float, int, int]] = []
        for track_id, track in self._tracks.items():
            prev_cx, prev_cy = track["centroid"]
            for det_idx, (curr_cx, curr_cy) in enumerate(det_centroids):
                dist = math.hypot(curr_cx - prev_cx, curr_cy - prev_cy)
                if dist <= self.max_distance:
                    candidate_pairs.append((dist, track_id, det_idx))

        candidate_pairs.sort(key=lambda item: item[0])

        for _, track_id, det_idx in candidate_pairs:
            if track_id in matched_tracks or det_idx in matched_dets:
                continue

            _, prev_cy = self._tracks[track_id]["centroid"]
            curr_cx, curr_cy = det_centroids[det_idx]
            class_name = detections[det_idx]["class_name"]

            self._tracks[track_id]["centroid"] = (curr_cx, curr_cy)
            self._tracks[track_id]["disappeared"] = 0
            if class_name in VEHICLE_TYPES:
                self._tracks[track_id]["class_votes"][class_name] += 1

            matched_tracks.add(track_id)
            matched_dets.add(det_idx)
            det_to_track[det_idx] = track_id

            # ตรวจการตัดเส้นเสมือน (รองรับทั้งรถวิ่งลงและรถวิ่งขึ้น)
            crossed_down = prev_cy < self.line_y <= curr_cy
            crossed_up = prev_cy > self.line_y >= curr_cy
            if (crossed_down or crossed_up) and track_id not in self.counted_ids:
                self.counted_ids.add(track_id)
                final_class = self._tracks[track_id]["class_votes"].most_common(1)[0][0]
                minute_idx = int(max(0.0, timestamp_sec) // 60) + 1
                self.total_counts[final_class] += 1
                self.minute_counts[minute_idx][final_class] += 1
                crossed_this_frame += 1

        for track_id in list(self._tracks.keys()):
            if track_id not in matched_tracks:
                self._tracks[track_id]["disappeared"] += 1
                if self._tracks[track_id]["disappeared"] > self.max_disappeared:
                    del self._tracks[track_id]

        for det_idx, det in enumerate(detections):
            if det_idx not in matched_dets:
                class_name = det["class_name"]
                if class_name not in VEHICLE_TYPES:
                    class_name = "car"
                det_to_track[det_idx] = self._register(det_centroids[det_idx], class_name)

        tracked_objects: List[dict] = []
        for det_idx, det in enumerate(detections):
            track_id = det_to_track[det_idx]
            majority_class = self._tracks[track_id]["class_votes"].most_common(1)[0][0]
            tracked_objects.append(
                {
                    "id": track_id,
                    "bbox": det["bbox"],
                    "centroid": det_centroids[det_idx],
                    "class_name": majority_class,
                    "counted": track_id in self.counted_ids,
                }
            )

        return tracked_objects, crossed_this_frame

    def build_minute_summary_df(self, total_duration_sec: float) -> pd.DataFrame:
        """สรุปยอดรถรายนาทีเป็นตาราง Pandas DataFrame สำหรับส่งออกเป็นไฟล์ CSV"""
        max_recorded_min = max(self.minute_counts.keys(), default=1)
        total_minutes = max(1, math.ceil(total_duration_sec / 60.0), max_recorded_min)

        rows = []
        for minute in range(1, total_minutes + 1):
            counts = self.minute_counts[minute]
            row_total = sum(counts[v] for v in VEHICLE_TYPES)
            start_min = minute - 1
            rows.append(
                {
                    "minute": minute,
                    "time_window": f"{start_min:02d}:00-{start_min:02d}:59",
                    "car": counts["car"],
                    "motorcycle": counts["motorcycle"],
                    "bus": counts["bus"],
                    "truck": counts["truck"],
                    "total_vehicles": row_total,
                }
            )

        return pd.DataFrame(rows)


if __name__ == "__main__":
    # ชุดทดสอบย่อย (Smoke Test): รถยนต์ข้ามเส้นในนาทีที่ 1 + รถจอดนิ่งไม่ข้ามเส้น + มอเตอร์ไซค์ข้ามเส้นในนาทีที่ 2
    counter = LineCounter(line_y=300)

    # นาทีที่ 1 (t = 10s): รถยนต์วิ่งผ่าน y=300 ส่วนรถอีกคันจอดนิ่งที่ y=150
    for step, cy in enumerate([260, 285, 310, 335]):
        sample_dets = [
            {"bbox": (150, cy - 30, 200, cy + 30), "class_name": "car", "confidence": 0.95},
            {"bbox": (400, 120, 450, 180), "class_name": "car", "confidence": 0.90},
        ]
        counter.update(sample_dets, timestamp_sec=10.0 + step * 0.1)

    # นาทีที่ 2 (t = 65s): มอเตอร์ไซค์วิ่งผ่าน y=300
    for step, cy in enumerate([275, 305, 330]):
        sample_dets = [
            {"bbox": (300, cy - 20, 330, cy + 20), "class_name": "motorcycle", "confidence": 0.92},
        ]
        counter.update(sample_dets, timestamp_sec=65.0 + step * 0.1)

    print("ยอดรวมทั้งหมด:", counter.total_counts)
    print("\nตารางสรุปรายนาที:")
    print(counter.build_minute_summary_df(total_duration_sec=70.0).to_string(index=False))