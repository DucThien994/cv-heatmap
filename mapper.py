import cv2
import numpy as np

class CourtMapper:
    def __init__(self):
        self.H = None

        # Kích thước sân cầu lông chuẩn (mm)
        # Sân đơn: 13400mm x 6100mm
        self.court_length_mm = 13400
        self.court_width_mm  = 6100

        # Scale hiển thị: 1mm = 0.05px
        self.scale  = 0.05
        self.out_h  = int(self.court_length_mm * self.scale)  # 670px
        self.out_w  = int(self.court_width_mm  * self.scale)  # 305px

    def calibrate(self, frame):
        # bắt điểm 4 góc sân 
        self.src_points = []
        display = frame.copy()

        labels = [
            "1: Top-Left",
            "2: Top-Right",
            "3: Bottom-Right",
            "4: Bottom-Left"
        ]

        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and len(self.src_points) < 4:
                self.src_points.append([x, y])
                cv2.circle(display, (x, y), 6, (0, 255, 0), -1)
                cv2.putText(display, labels[len(self.src_points) - 1],
                            (x + 8, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow("Calibrate - Click 4 corners", display)
                print(f"Clicked {labels[len(self.src_points) - 1]}: ({x}, {y})")


        # Thu nhỏ cửa sổ về 1280x720
        cv2.namedWindow("Calibrate - Click 4 corners", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Calibrate - Click 4 corners", 1280, 720)
        cv2.imshow("Calibrate - Click 4 corners", display)
        cv2.setMouseCallback("Calibrate - Click 4 corners", mouse_callback)
        print("Click lần lượt 4 góc sân: Top-Left → Top-Right → Bottom-Right → Bottom-Left")

        while len(self.src_points) < 4:
            cv2.waitKey(1)

        cv2.waitKey(1000)
        cv2.destroyAllWindows()

        dst_points = np.array([
            [0,        0       ],
            [self.out_w, 0     ],
            [self.out_w, self.out_h],
            [0,        self.out_h]
        ], dtype=np.float32)

        src = np.array(self.src_points, dtype=np.float32)
        self.H = cv2.findHomography(src, dst_points)[0]
        print("Homography tính xong!")
        return self.H

    def image_to_court(self, img_point):
        """Chuyển tọa độ pixel trong ảnh → tọa độ trên sân thực"""
        if self.H is None:
            raise ValueError("Chưa calibrate! Gọi calibrate() trước.")

        pt = np.array([[img_point]], dtype=np.float32)
        court_pt = cv2.perspectiveTransform(pt, self.H)
        x, y = court_pt[0][0]
        return (int(x), int(y))

    def save(self, path="homography.npy"):
        np.save(path, self.H)
        print(f"Đã lưu: {path}")

    def load(self, path="homography.npy"):
        self.H = np.load(path)
        print(f"Đã load: {path}")