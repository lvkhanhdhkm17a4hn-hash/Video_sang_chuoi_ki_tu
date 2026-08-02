import numpy as np
import cv2
from paddleocr import TextDetection


class PaddleEngine:

    def __init__(self, model_name="PP-OCRv6_medium_det"):
        self.detector = TextDetection(
            model_name=model_name,
            enable_mkldnn=False
        )

    def detect_text(self, image):
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        results = self.detector.predict(image, batch_size=1)

        boxes = []

        if not results:
            return boxes

        for res in results:
            polys = res.get("dt_polys", [])

            for points in polys:
                boxes.append({"points": points})

        return self._sort_reading_order(boxes)

    @staticmethod
    def _sort_reading_order(boxes, line_tolerance_ratio=0.6):
        if not boxes:
            return boxes

        enriched = []
        for box in boxes:
            pts = np.array(box["points"], dtype=np.float32)
            y_center = float(np.mean(pts[:, 1]))
            x_center = float(np.mean(pts[:, 0]))
            height = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
            enriched.append({
                **box,
                "_y": y_center,
                "_x": x_center,
                "_h": max(height, 1.0),
            })

        enriched.sort(key=lambda b: b["_y"])

        lines = []
        for box in enriched:
            placed = False
            for line in lines:
                ref = line[0]
                tolerance = ref["_h"] * line_tolerance_ratio
                if abs(box["_y"] - ref["_y"]) <= tolerance:
                    line.append(box)
                    placed = True
                    break
            if not placed:
                lines.append([box])

        ordered = []
        for line in lines:
            line.sort(key=lambda b: b["_x"])
            ordered.extend(line)

        for box in ordered:
            box.pop("_y", None)
            box.pop("_x", None)
            box.pop("_h", None)

        return ordered

    def crop(self, image, points):

        try:
            pts = np.array(points, dtype=np.int32)

            x_min = max(int(np.min(pts[:, 0])), 0)
            y_min = max(int(np.min(pts[:, 1])), 0)
            x_max = min(int(np.max(pts[:, 0])), image.shape[1])
            y_max = min(int(np.max(pts[:, 1])), image.shape[0])

            if x_max <= x_min or y_max <= y_min:
                return None

            return image[y_min:y_max, x_min:x_max]

        except Exception:
            return None