from detector import VideoDetector
from preprocess import ImagePreprocessor
from paddle_engine import PaddleEngine
from vietocr_engine import VietOCREngine
from fusion import Fusion
from duplicate import DuplicateRemover
from output import OutputWriter

import cv2
import os
import traceback


VIDEO_PATH = "input/video.mp4"

SAVE_FRAME = True
SAVE_CROP = True
MIN_CONFIDENCE = 0.55


def main():

    print("=" * 50)
    print("VIDEO OCR")
    print("=" * 50)

    if not os.path.exists(VIDEO_PATH):
        print(f"Không tìm thấy video: {VIDEO_PATH}")
        return

    detector = VideoDetector(
        VIDEO_PATH,
        frame_skip=30
    )
    paddle = PaddleEngine()
    vietocr = VietOCREngine()

    duplicate = DuplicateRemover()

    os.makedirs("output", exist_ok=True)
    os.makedirs("output/frames", exist_ok=True)
    os.makedirs("output/crops", exist_ok=True)

    frame_total = 0

    for frame_id, frame in detector.get_frames():

        frame_total += 1

        print(f"\n===== Frame {frame_id} =====")
        processed = ImagePreprocessor.process(frame)

        try:
            boxes = paddle.detect_text(processed)
        except Exception:
            print("Lỗi PaddleOCR (detect):")
            traceback.print_exc()
            continue

        print("Số vùng chữ:", len(boxes))

        if SAVE_FRAME:
            cv2.imwrite(
                f"output/frames/frame_{frame_id}.jpg",
                frame
            )

        crop_index = 0
        for box in boxes:
            crop = paddle.crop(frame, box["points"])

            if crop is None:
                continue

            if crop.size == 0:
                continue

            if SAVE_CROP:
                cv2.imwrite(
                    f"output/crops/frame_{frame_id}_{crop_index}.jpg",
                    crop
                )

            try:
                text, prob = vietocr.recognize(crop)
            except Exception:
                print("Lỗi VietOCR (recognize):")
                traceback.print_exc()
                text, prob = "", 0.0

            print("------------------------")
            print(f"VietOCR: {text!r}  (conf={prob:.2f})")

            if Fusion.accept(text, prob, min_prob=MIN_CONFIDENCE):
                duplicate.add(text)
            else:
                print("  -> Bỏ qua (rỗng hoặc độ tin cậy thấp)")

            crop_index += 1

    OutputWriter.save(
        duplicate.get_result()
    )

    print("\n")
    print("=" * 50)
    print("Hoàn thành")
    print(f"Đã xử lý {frame_total} frame")
    print("Kết quả: output/result.txt")
    print("=" * 50)


if __name__ == "__main__":
    main()