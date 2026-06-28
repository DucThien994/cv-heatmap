import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import json

class HeatmapGenerator:
    def __init__(self, court_width_px, court_height_px):
        self.W = court_width_px   # 305
        self.H = court_height_px  # 670

    def generate(self, positions, sigma=15):
        """
        Tạo heatmap từ list tọa độ
        sigma: độ mượt, tăng lên nếu muốn blur nhiều hơn
        """
        heatmap = np.zeros((self.H, self.W), dtype=np.float32)

        for p in positions:
            x, y = p['court_x'], p['court_y']
            # Chỉ lấy điểm nằm trong sân
            if 0 <= x < self.W and 0 <= y < self.H:
                heatmap[y, x] += 1

        # Gaussian blur để tạo vùng nhiệt mượt
        heatmap = gaussian_filter(heatmap, sigma=sigma)

        # Normalize về [0, 1]
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        return heatmap

    def draw_court_lines(self, ax):
        """Vẽ đường kẻ sân cầu lông lên heatmap"""
        W, H = self.W, self.H
        kw = dict(color='white', linewidth=1.5, alpha=0.9)

        # Biên ngoài sân
        ax.plot([0, W, W, 0, 0], [0, 0, H, H, 0], **kw)

        # Lưới net (giữa sân)
        ax.axhline(H / 2, color='white', linewidth=2.5, alpha=1.0)

        # Short service line (cách net 1.98m = 14.8% chiều dài)
        offset = H * 0.148
        ax.axhline(H / 2 - offset, **kw)
        ax.axhline(H / 2 + offset, **kw)

        # Back boundary line đôi (cách cuối 0.76m = 5.7%)
        back = H * 0.057
        ax.axhline(back,     **kw)
        ax.axhline(H - back, **kw)

        # Center line dọc
        ax.axvline(W / 2, **kw)

    def visualize(self, heatmap, output_path="heatmap_final.png"):
        fig, ax = plt.subplots(figsize=(6, 12))

        # Nền xanh lá sân cầu lông
        court_bg = np.full((self.H, self.W, 3), [60, 140, 60], dtype=np.uint8)
        ax.imshow(court_bg, extent=[0, self.W, self.H, 0])

        # Chỉ hiện màu nhiệt ở vùng có hoạt động (> 5%), vùng còn lại trong suốt
        masked = np.ma.masked_where(heatmap < 0.05, heatmap)
        im = ax.imshow(
            masked,
            cmap='jet',
            alpha=0.75,
            extent=[0, self.W, self.H, 0],
            vmin=0, vmax=1
        )

        self.draw_court_lines(ax)
        plt.colorbar(im, ax=ax, label='Mức độ hoạt động')
        ax.set_title("Badminton Player Activity Heatmap", fontsize=13)
        ax.set_xlabel("Chiều ngang sân (px)")
        ax.set_ylabel("Chiều dọc sân (px)")
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"Đã lưu heatmap: {output_path}")

    @staticmethod
    def load_positions(path="positions.json"):
        with open(path, 'r') as f:
            return json.load(f)