import cv2
import numpy as np

class PlayerDetector:


    # Tuning 
    WARMUP_FRAMES    = 60     
    REINIT_EVERY     = 90     
    # ── Zone filter (image space) ──────────────────────────────────────
    # player gần camera luôn có foot_y cao hơn player xa.
    #   player đối diện  foot_y ≈ 55–62 % frame height
    #   player gần       foot_y ≈ 70–92 % frame height
    # → NEAR_THRESH=0.65 cắt sạch player đối diện
    NEAR_THRESH      = 0.65   # foot_y phải > ngưỡng này  (fix Failure 1)
    MAX_FOOT_Y       = 0.92   # foot_y phải < ngưỡng này  (fix Failure 2)

    #Blob geometry filter 
    MIN_AREA         = 700
    MAX_AREA         = 35000
    MIN_ASPECT       = 0.8
    MAX_ASPECT       = 5.0
    MIN_SOLIDITY     = 0.40

    # MOG2 learning rate
    MOG2_LEARN_RATE  = 0.002

    # ── Tracker validation 
    IOU_VALID_THRESH = 0.12   
    COLOR_ALPHA      = 0.05   
    COLOR_GATE       = 0.30   

    def __init__(self):
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=35, detectShadows=True
        )
        self._k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,  3))
        self._k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))

        self.roi_mask:    np.ndarray | None = None
        self._frame_h:    int               = 0
        self._zone_min_y: int               = 0   
        self._zone_max_y: int               = 0   

        self._tracker:     object | None     = None
        self._track_box:   tuple | None      = None
        self._centroid:    tuple | None      = None
        self._color_model: np.ndarray | None = None

        self._frame_count  = 0
        self._initialized  = False
        self._last_fg:     np.ndarray | None = None

    # ROI
    def set_roi(self, frame_shape: tuple, court_points: list):
        h, w = frame_shape[:2]
        self._frame_h    = h
        self._zone_min_y = int(h * self.NEAR_THRESH)
        self._zone_max_y = int(h * self.MAX_FOOT_Y)

        self.roi_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(self.roi_mask,
                     [np.array(court_points, dtype=np.int32)], 255)
        print(f"ROI set | ZONE: {self._zone_min_y}px < foot_y < {self._zone_max_y}px "
              f"({self.NEAR_THRESH*100:.0f}%–{self.MAX_FOOT_Y*100:.0f}% frame height)")

    #Background update gọi mỗi frame) 
    def update_bg(self, frame: np.ndarray):
       
        proc = cv2.bilateralFilter(frame, d=5, sigmaColor=50, sigmaSpace=50)

        fg = self.bg.apply(proc, learningRate=self.MOG2_LEARN_RATE)
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)  

        if self.roi_mask is not None:
            fg = cv2.bitwise_and(fg, self.roi_mask)

        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN,  self._k_open,  iterations=1)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._k_close, iterations=2)
        fg = cv2.dilate(fg, self._k_close, iterations=1)

        self._last_fg = fg
        self._frame_count += 1

    #Blob detection với dual zone filter
    def _detect_blob(self, fg: np.ndarray,
                     frame: np.ndarray | None = None) -> tuple | None:
        
        cnts = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        best        = None
        best_area   = 0
        best_score  = -1.0

        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if not (self.MIN_AREA < area < self.MAX_AREA):
                continue

            hull_area = cv2.contourArea(cv2.convexHull(cnt))
            if hull_area < 1 or area / hull_area < self.MIN_SOLIDITY:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            if not (self.MIN_ASPECT < h / (w + 1e-5) < self.MAX_ASPECT):
                continue

            foot_y = y + h

            # ── Dual zone filter 
            if foot_y <= self._zone_min_y:   # player đối diện
                continue
            if foot_y >= self._zone_max_y:   # line judge/ rìa frame
                continue

            bbox = (x, y, w, h)

            color_sim = 1.0  
            if frame is not None and self._color_model is not None:
                color_sim = self._color_similarity(frame, bbox)
                if color_sim < self.COLOR_GATE:
                    continue  # màu không khớp → bỏ qua

            if area > best_area or (area > best_area * 0.85 and color_sim > best_score):
                best_area  = area
                best_score = color_sim
                best       = bbox

        return best

    # ── Color Histogram Model ─────────────────────────────────────────────
    def _build_color_hist(self, frame: np.ndarray, bbox: tuple) -> np.ndarray:
        #HSV histogram (18×16 bins) từ vùng thân trên [10%–60%] của bbox
        x, y, w, h = [int(v) for v in bbox]
        y0  = max(0, y + int(h * 0.10))
        y1  = max(0, y + int(h * 0.60))
        roi = frame[y0:y1, max(0, x):max(0, x + w)]
        if roi.size == 0:
            return np.zeros((18, 16), dtype=np.float32)
        hsv  = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [18, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
        return hist

    def _color_similarity(self, frame: np.ndarray, bbox: tuple) -> float:
        if self._color_model is None:
            return 1.0
        hist = self._build_color_hist(frame, bbox)
        dist = cv2.compareHist(hist, self._color_model, cv2.HISTCMP_BHATTACHARYYA)
        return 1.0 - float(dist)

    #IoU validation 
    @staticmethod
    def _fg_overlap(bbox: tuple, fg: np.ndarray) -> float:
        x, y, w, h = [int(v) for v in bbox]
        H, W = fg.shape
        x1, y1 = max(0, x),     max(0, y)
        x2, y2 = min(x + w, W), min(y + h, H)
        if x2 <= x1 or y2 <= y1:
            return 0.0
        return float(np.count_nonzero(fg[y1:y2, x1:x2])) / ((x2-x1)*(y2-y1) + 1e-6)

    #Tracker init
    def _new_csrt(self):
        for factory in [
            lambda: cv2.TrackerCSRT_create(),
            lambda: cv2.legacy.TrackerCSRT_create(),
        ]:
            try:
                return factory()
            except AttributeError:
                continue
        raise RuntimeError(
            "CSRT tracker không khả dụng.\n"
            "Chạy: pip uninstall opencv-python -y && pip install opencv-contrib-python"
        )

    def _init_tracker(self, frame: np.ndarray, bbox: tuple):
        bbox = tuple(int(v) for v in bbox)
        t = self._new_csrt()
        t.init(frame, bbox)
        self._tracker     = t
        self._track_box   = bbox
        x, y, w, h        = bbox
        self._centroid    = (x + w // 2, y + h // 2)
        self._color_model = self._build_color_hist(frame, bbox)
        self._initialized = True

    def detect(self, frame: np.ndarray) -> list[tuple]:
        fg = self._last_fg
        if fg is None:
            return []

        # Phase 1: Warmup
        if self._frame_count <= self.WARMUP_FRAMES:
            return []

        # Phase 2 Periodic reinit
        needs_reinit = (
            not self._initialized
            or self._frame_count % self.REINIT_EVERY == 0
        )

        if needs_reinit:
            blob = self._detect_blob(fg, frame)
            if blob:
                self._init_tracker(frame, blob)
            return [self._track_box] if self._track_box else []

        # Phase 3: CSRT update + IoU validate
        ok, raw = self._tracker.update(frame)
        if not ok:
            # CSRT report fail → re-detect ngay với color gate
            blob = self._detect_blob(fg, frame)
            if blob:
                self._init_tracker(frame, blob)
                return [self._track_box]
            self._initialized = False
            return []

        bbox    = tuple(map(int, raw))
        overlap = self._fg_overlap(bbox, fg)

        if overlap < self.IOU_VALID_THRESH:
            # Tracker drift ra ngoài fg → re-detect với color gate
            blob = self._detect_blob(fg, frame)
            if blob:
                self._init_tracker(frame, blob)
                return [self._track_box]
            # Không tìm được blob phù hợp → giữ vị trí cũ (tránh mất điểm)
            return [self._track_box] if self._track_box else []

        # Tracker hợp lệ
        self._track_box = bbox
        x, y, w, h      = bbox
        self._centroid   = (x + w // 2, y + h // 2)

        # EMA cập nhật color model
        new_hist = self._build_color_hist(frame, bbox)
        if self._color_model is not None:
            self._color_model = (
                (1 - self.COLOR_ALPHA) * self._color_model
                + self.COLOR_ALPHA * new_hist
            )

        return [bbox]

    #Foot position 
    def get_foot_position(self, bbox: tuple) -> tuple:
        x, y, w, h = bbox
        return (x + w // 2, y + h)

    #Reset 
    def reset(self):
        self._tracker     = None
        self._track_box   = None
        self._centroid    = None
        self._color_model = None
        self._initialized = False
        self._frame_count = 0
        self._last_fg     = None
