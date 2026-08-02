import cv2


class VideoDetector:
    def __init__(self, video_path, frame_skip=1):
        self.video_path = video_path
        self.frame_skip = max(1, frame_skip)

    def get_frames(self):
        cap = cv2.VideoCapture(self.video_path)

        frame_id = 0

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            if frame_id % self.frame_skip == 0:
                yield frame_id, frame

            frame_id += 1

        cap.release()