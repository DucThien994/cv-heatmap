import cv2
import json
import numpy as np
from detector import PlayerDetector
from mapper import CourtMapper
from heatmap import HeatmapGenerator

VIDEO_PATH       = "badminton_03.mp4"
HOMOGRAPHY_PATH  = "homography.npy"
POSITIONS_PATH   = "positions.json"
HEATMAP_PATH     = "heatmap_final.png"
SAMPLE_EVERY     = 6             # Detect 1 frame mỗi 6 frame
DURATION_MINUTES = 7.8   # 7p48s — kết thúc set 1

PLAYER_COLORS = {0: (0, 255, 0), 1: (0, 128, 255)}

def step1_calibrate():
    cap = cv2.VideoCapture(VIDEO_PATH)
    ret, first_frame = cap.read()
    cap.release()
    if not ret:
        print("Không đọc được video!")
        return

    mapper = CourtMapper()
    mapper.calibrate(first_frame)
    mapper.save(HOMOGRAPHY_PATH)
    np.save("court_points.npy", np.array(mapper.src_points))
    print("Đã lưu court_points.npy")

def step2_collect():
    detector = PlayerDetector()
    mapper   = CourtMapper()
    mapper.load(HOMOGRAPHY_PATH)

    cap_temp = cv2.VideoCapture(VIDEO_PATH)
    ret, first_frame = cap_temp.read()
    cap_temp.release()
    if not ret:
        print("Không đọc được video!")
        return

    court_points = np.load("court_points.npy").tolist()
    detector.set_roi(first_frame.shape, court_points)

    cap        = cv2.VideoCapture(VIDEO_PATH)
    fps        = cap.get(cv2.CAP_PROP_FPS)
    max_frames = int(DURATION_MINUTES * 60 * fps)

    positions   = []
    frame_idx   = 0
    total_saved = 0

    print("Đang xử lý video...")

    while cap.isOpened() and frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        detector.update_bg(frame)

        # detect() chỉ chạy trên frame được sample
        if frame_idx % SAMPLE_EVERY == 0:
            bboxes = detector.detect(frame)

            for bbox in bboxes:
                foot_img  = detector.get_foot_position(bbox)
                court_pos = mapper.image_to_court(foot_img)
                cx, cy    = court_pos

                # Loại điểm ngoài biên sân 
                if not (0 <= cx < mapper.out_w and 0 <= cy < mapper.out_h):
                    continue

                positions.append({
                    'player_id': 0,
                    'court_x':   cx,
                    'court_y':   cy,
                    'time':      round(frame_idx / fps, 2)
                })
                total_saved += 1

            if frame_idx % 300 == 0:
                debug = frame.copy()
                for player_id, bbox in enumerate(bboxes):
                    x, y, w, h = bbox
                    color = PLAYER_COLORS.get(player_id, (255, 255, 255))
                    cv2.rectangle(debug, (x, y), (x+w, y+h), color, 2)
                    foot = detector.get_foot_position(bbox)
                    cv2.circle(debug, foot, 6, color, -1)
                    cv2.putText(debug, f"P{player_id}",
                                (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, color, 2)

                elapsed = frame_idx / fps
                print(f"  {elapsed:.0f}s | players: {len(bboxes)} | saved: {total_saved}")

                cv2.namedWindow("Debug", cv2.WINDOW_NORMAL)
                cv2.resizeWindow("Debug", 1280, 720)
                cv2.imshow("Debug", debug)
                if cv2.waitKey(1) == 27:
                    break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()

    with open(POSITIONS_PATH, 'w') as f:
        json.dump(positions, f, indent=2)

    print(f"Bước 2 xong! Tổng {total_saved} điểm → {POSITIONS_PATH}")

def step3_heatmap():
    mapper = CourtMapper()
    mapper.load(HOMOGRAPHY_PATH)

    all_positions = HeatmapGenerator.load_positions(POSITIONS_PATH)
    print(f"Load {len(all_positions)} điểm từ {POSITIONS_PATH}")

    gen = HeatmapGenerator(mapper.out_w, mapper.out_h)

    # Heatmap gộp 2 vận động viên
    gen.visualize(gen.generate(all_positions, sigma=15), output_path=HEATMAP_PATH)
    print(f"Heatmap tổng: {HEATMAP_PATH}")

    # Heatmap riêng từng vận động viên
    for pid in [0, 1]:
        subset = [p for p in all_positions if p.get('player_id') == pid]
        if not subset:
            continue
        out = HEATMAP_PATH.replace(".png", f"_player{pid}.png")
        gen.visualize(gen.generate(subset, sigma=15), output_path=out)
        print(f"Heatmap player {pid}: {out}")

    print("Bước 3 xong!")

# ===================== CHẠY ========================
if __name__ == "__main__":
    print("=== BƯỚC 1: Calibrate homography ===")
    step1_calibrate()

    print("\n=== BƯỚC 2: Thu thập tọa độ 2 vận động viên ===")
    step2_collect()

    print("\n=== BƯỚC 3: Vẽ heatmap ===")
    step3_heatmap()
