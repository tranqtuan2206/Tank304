"""
╔══════════════════════════════════════════════════════════════════╗
║    FILE 3: GAME XE TĂNG - ĐIỀU KHIỂN BẰNG AI HYBRID CNN-LSTM   ║
║    Game_Tank_304.py                                              ║
╚══════════════════════════════════════════════════════════════════╝

Cách hoạt động real-time:
─────────────────────────
1. Main thread: đọc webcam → MediaPipe → cập nhật frame buffer
2. AI thread (nền): khi buffer đủ 30 frames → model.predict() → trả kết quả
3. Render thread (main): vẽ game + webcam background @ 30fps
"""

import cv2
import mediapipe as mp
import numpy as np
import pygame
import sys
import math
import threading
import queue
import time
import random
from collections import deque
from pathlib import Path
from datetime import datetime

import tensorflow as tf

# ══════════════════════════════════════════════════════
#  CẤU HÌNH
# ══════════════════════════════════════════════════════
MODEL_PATH    = "hybrid_tank_model.h5"
NORM_PARAMS   = "norm_params.npy"

WINDOW_W      = 960     # Chiều rộng cửa sổ game
WINDOW_H      = 540     # Chiều cao cửa sổ game
FPS_TARGET    = 30      # FPS mục tiêu

SEQUENCE_LEN  = 30      # Số frame buffer
TANK_SPEED    = 3       # Pixel/frame xe tăng di chuyển
PREDICT_EVERY = 15      # Predict sau mỗi N frames

# Mapping class index → (dx, dy, angle_degree)
DIRECTION_MAP = {
    0: ( 0,  0,   0, "Đứng im"),
    1: ( 0, -1,  90, "Lên"),
    2: ( 1, -1,  45, "Lên-Phải"),
    3: (-1, -1, 135, "Lên-Trái"),
    4: ( 1,  0,   0, "Phải"),
    5: (-1,  0, 180, "Trái"),
    6: ( 0,  1, 270, "Xuống"),
    7: ( 1,  1, 315, "Xuống-Phải"),
    8: (-1,  1, 225, "Xuống-Trái"),
}

# Màu cho từng hướng
DIRECTION_COLORS = {
    0: (150, 150, 150),  
    1: (0, 255, 80),     
    2: (0, 100, 255),    
    3: (255, 165, 0),    
    4: (255, 220, 0),    
    5: (0, 220, 160),    
    6: (160, 255, 0),    
    7: (0, 160, 255),    
    8: (255, 80, 160),   
}


# ══════════════════════════════════════════════════════
#  LOGIC GIỚI HẠN ĐIỂM THEO NĂM (EASTER EGG 30/4)
# ══════════════════════════════════════════════════════
def get_max_score():
    """Tính toán max score dựa trên ngày 30/4 hàng năm"""
    now = datetime.now()
    base_score = 51
    base_year = 2026
    target_month = 4
    target_day = 30
    
    years_diff = now.year - base_year
    
    # Nếu chưa tới ngày 30/4 của năm nay thì trừ đi 1 năm
    if (now.month, now.day) < (target_month, target_day):
        years_diff -= 1
        
    return max(base_score, base_score + years_diff)


# ══════════════════════════════════════════════════════
#  HÀM TỰ VẼ CỔNG DINH ĐỘC LẬP (KHÔNG CỜ)
# ══════════════════════════════════════════════════════
def create_gate_surface(width=80, height=45):
    """Vẽ Cổng sắt và trụ đá bằng Toán học"""
    surf = pygame.Surface((width, height), pygame.SRCALPHA)
    
    # 1. Vẽ 2 Trụ đá 2 bên
    pillar_color = (180, 180, 180)
    pygame.draw.rect(surf, pillar_color, (0, 0, 15, height), border_radius=2)
    pygame.draw.rect(surf, pillar_color, (width - 15, 0, 15, height), border_radius=2)
    
    # 2. Vẽ hàng rào sắt ở giữa
    iron_color = (40, 50, 40)
    pygame.draw.rect(surf, iron_color, (15, height//2, width - 30, 6)) # Thanh ngang giữa
    pygame.draw.rect(surf, iron_color, (15, height - 10, width - 30, 6)) # Thanh ngang dưới
    
    # Vẽ các cọc dọc nhọn
    for x in range(20, width - 15, 8):
        pygame.draw.rect(surf, iron_color, (x, height//2 - 10, 3, height//2 + 10))
        # Mũi nhọn
        pygame.draw.polygon(surf, iron_color, [(x, height//2 - 10), (x+1, height//2 - 14), (x+3, height//2 - 10)])
        
    return surf


# ══════════════════════════════════════════════════════
#  TẢI MÔ HÌNH & NORM PARAMS
# ══════════════════════════════════════════════════════
def load_model_and_params():
    if not Path(MODEL_PATH).exists():
        print(f"[LỖI] Không tìm thấy '{MODEL_PATH}'.")
        sys.exit(1)

    print("  Đang tải model CNN-LSTM...")
    tf.get_logger().setLevel('ERROR')
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"  ✓ Model loaded: {model.input_shape} → {model.output_shape}")

    norm_min, norm_max = None, None
    if Path(NORM_PARAMS).exists():
        params = np.load(NORM_PARAMS)
        norm_min, norm_max = params[0], params[1]
        print("  ✓ Normalization params loaded.")

    return model, norm_min, norm_max


# ══════════════════════════════════════════════════════
#  AI PREDICTION THREAD
# ══════════════════════════════════════════════════════
class AIPredictor:
    def __init__(self, model, norm_min, norm_max):
        self.model = model
        self.norm_min = norm_min
        self.norm_max = norm_max

        self.predict_queue = queue.Queue(maxsize=1) 
        self.result_queue  = queue.Queue(maxsize=1)

        self._running = True
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _normalize(self, seq: np.ndarray) -> np.ndarray:
        if self.norm_min is not None:
            return 2.0 * (seq - self.norm_min) / (self.norm_max - self.norm_min + 1e-8) - 1.0
        return seq

    def _worker(self):
        while self._running:
            try:
                sequence = self.predict_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            seq_norm = self._normalize(sequence.copy())
            inp = np.expand_dims(seq_norm, axis=0).astype(np.float32)

            probs = self.model.predict(inp, verbose=0)[0]
            direction = int(np.argmax(probs))
            confidence = float(np.max(probs))

            try:
                self.result_queue.put_nowait((direction, confidence, probs))
            except queue.Full:
                pass

    def submit(self, sequence: np.ndarray):
        try:
            self.predict_queue.put_nowait(sequence.copy())
        except queue.Full:
            pass 

    def get_result(self):
        try:
            return self.result_queue.get_nowait()
        except queue.Empty:
            return None

    def stop(self):
        self._running = False
        self.thread.join(timeout=2)


# ══════════════════════════════════════════════════════
#  XE TĂNG T-59 (Số hiệu 390 + Hoạt ảnh Cờ Giải Phóng)
# ══════════════════════════════════════════════════════
class Tank:
    def __init__(self, x, y):
        self.x = float(x)
        self.y = float(y)
        self.angle = 0.0          
        self.target_angle = 0.0   
        self.direction = 0        
        self.trail = deque(maxlen=30)  

        # Biến đếm frame để xử lý animation vẫy cờ
        self.wave_frame = 0.0
        # Đẻ ra 4 bức ảnh tĩnh với độ võng của cờ (wave_offset) khác nhau (-3, 0, 3, 0)
        self._base_surfaces = [self._create_tank_surface(offset) for offset in [-3, 0, 3, 0]]
        self._base_surface = self._base_surfaces[0]

    def _create_tank_surface(self, wave_offset: int) -> pygame.Surface:
        # Tăng size lên 100 để chứa cái cờ bay lòi ra phía sau đuôi ko bị cắt xén
        size = 100
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        cx, cy = size // 2, size // 2

        # Màu quân đội T-59
        body_color = (65, 80, 35)
        track_color = (30, 35, 25)
        turret_color = (55, 70, 25)

        # Xích xe
        pygame.draw.rect(surf, track_color, (cx - 30, cy - 22, 60, 12), border_radius=4)
        pygame.draw.rect(surf, track_color, (cx - 30, cy + 10, 60, 12), border_radius=4)

        # Thân xe
        pygame.draw.rect(surf, body_color, (cx - 28, cy - 14, 56, 28), border_radius=6)

        # Nòng súng 100mm (kèm bầu hút khói)
        pygame.draw.rect(surf, body_color, (cx, cy - 3, 38, 6))
        pygame.draw.rect(surf, (45, 60, 20), (cx + 15, cy - 5, 10, 10), border_radius=2)

        # Tháp pháo (ĐÃ BỎ NGÔI SAO)
        pygame.draw.circle(surf, turret_color, (cx - 2, cy), 16)
        pygame.draw.circle(surf, (40, 50, 15), (cx - 2, cy), 16, 2) 

        # Số hiệu 390
        try:
            font = pygame.font.SysFont("Impact", 12) 
        except:
            font = pygame.font.SysFont("Arial", 12, bold=True)
            
        text_390 = font.render("390", True, (240, 240, 240))
        surf.blit(text_390, (cx - 12, cy + 1))

        # ─── VẼ CỜ GIẢI PHÓNG (ĐUÔI XE) VẪY THEO GIÓ ───
        # Nửa đỏ (trên)
        red_poly = [
            (cx - 26, cy - 8),                     # Góc trên phải (Neo vào đuôi xe)
            (cx - 48, cy - 8 + wave_offset),       # Góc trên trái (Đuôi cờ vẫy)
            (cx - 48, cy + wave_offset),           # Góc giữa trái
            (cx - 26, cy)                          # Góc giữa phải (Neo vào đuôi xe)
        ]
        pygame.draw.polygon(surf, (220, 30, 30), red_poly)

        # Nửa xanh dương (dưới)
        blue_poly = [
            (cx - 26, cy),                         # Góc giữa phải (Neo)
            (cx - 48, cy + wave_offset),           # Góc giữa trái
            (cx - 48, cy + 8 + wave_offset),       # Góc dưới trái (Đuôi cờ vẫy)
            (cx - 26, cy + 8)                      # Góc dưới phải (Neo)
        ]
        pygame.draw.polygon(surf, (30, 130, 220), blue_poly)

        # Sao vàng 5 cánh ở giữa cờ
        star_color = (255, 255, 0)
        sx, sy = cx - 37, cy + wave_offset // 2
        points = [
            (sx, sy-3), (sx+1, sy-1), (sx+3, sy-1), 
            (sx+1, sy+1), (sx+2, sy+3), (sx, sy+1), 
            (sx-2, sy+3), (sx-1, sy+1), (sx-3, sy-1), (sx-1, sy-1)
        ]
        pygame.draw.polygon(surf, star_color, points)

        return surf

    def update(self, direction: int):
        self.direction = direction
        dx, dy, target_angle, _ = DIRECTION_MAP[direction]

        # Xử lý Vết di chuyển
        if dx != 0 or dy != 0:
            self.trail.append((int(self.x), int(self.y)))
            
            # ANIMATION CỜ: Chỉ vẫy khi xe có di chuyển
            self.wave_frame += 0.4
            if self.wave_frame >= 4:
                self.wave_frame = 0.0

        # Cập nhật hình ảnh xe tăng (có cờ đang vẫy) vào base_surface
        self._base_surface = self._base_surfaces[int(self.wave_frame)]

        # Tính toán di chuyển
        diag_factor = 0.707 if (dx != 0 and dy != 0) else 1.0
        self.x += dx * TANK_SPEED * diag_factor
        self.y += dy * TANK_SPEED * diag_factor

        # Tính toán góc quay mượt mà
        if dx != 0 or dy != 0:
            self.target_angle = float(target_angle)

        angle_diff = (self.target_angle - self.angle + 360) % 360
        if angle_diff > 180:
            angle_diff -= 360
        self.angle += angle_diff * 0.15  

        self.x = max(50, min(WINDOW_W - 50, self.x))
        self.y = max(50, min(WINDOW_H - 50, self.y))

    def draw(self, surface: pygame.Surface):
        for i, (tx, ty) in enumerate(self.trail):
            alpha = int(200 * (i / len(self.trail)))
            radius = max(1, int(3 * (i / len(self.trail))))
            color = (*DIRECTION_COLORS.get(self.direction, (100, 200, 100))[:3], alpha)
            trail_surf = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
            pygame.draw.circle(trail_surf, color, (radius, radius), radius)
            surface.blit(trail_surf, (tx - radius, ty - radius))

        rotated_tank = pygame.transform.rotate(self._base_surface, -self.angle)
        rect = rotated_tank.get_rect(center=(int(self.x), int(self.y)))
        surface.blit(rotated_tank, rect)


# ══════════════════════════════════════════════════════
#  HUD (Heads-Up Display)
# ══════════════════════════════════════════════════════
class HUD:
    def __init__(self, font_large, font_medium, font_small):
        self.font_l = font_large
        self.font_m = font_medium
        self.font_s = font_small

    def draw(self, surface, direction, confidence, probs,
             buffer_fill, fps, hand_detected):
        w, h = surface.get_size()

        panel_w = 220
        panel_h = 310
        panel_x = w - panel_w - 10
        panel_y = 10

        panel_surf = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
        panel_surf.fill((10, 15, 25, 180))
        pygame.draw.rect(panel_surf, (0, 200, 100, 150), (0, 0, panel_w, panel_h), 1, border_radius=8)
        surface.blit(panel_surf, (panel_x, panel_y))

        title = self.font_m.render("AI PREDICTION", True, (0, 220, 110))
        surface.blit(title, (panel_x + 10, panel_y + 8))

        _, _, _, dir_name = DIRECTION_MAP[direction]
        dir_color = DIRECTION_COLORS[direction]
        dir_text = self.font_l.render(dir_name, True, dir_color)
        surface.blit(dir_text, (panel_x + 10, panel_y + 30))

        conf_text = self.font_s.render(f"Confidence: {confidence*100:.1f}%", True, (200, 200, 200))
        surface.blit(conf_text, (panel_x + 10, panel_y + 58))
        bar_w = int((panel_w - 20) * confidence)
        pygame.draw.rect(surface, (40, 40, 50), (panel_x + 10, panel_y + 70, panel_w - 20, 8), border_radius=4)
        bar_color = (0, 220, 100) if confidence > 0.7 else (220, 180, 0) if confidence > 0.4 else (220, 60, 60)
        if bar_w > 0:
            pygame.draw.rect(surface, bar_color, (panel_x + 10, panel_y + 70, bar_w, 8), border_radius=4)

        if probs is not None:
            label_y = panel_y + 88
            label_s = self.font_s.render("Xác suất từng hướng:", True, (160, 160, 180))
            surface.blit(label_s, (panel_x + 10, label_y))
            label_y += 16

            for i in range(9): 
                _, _, _, name = DIRECTION_MAP[i]
                prob = probs[i] if i < len(probs) else 0.0
                bar_fill = int((panel_w - 90) * prob)
                col = DIRECTION_COLORS[i]

                name_surf = self.font_s.render(f"{name[:8]}", True,
                    col if i == direction else (130, 130, 140))
                surface.blit(name_surf, (panel_x + 8, label_y))

                pygame.draw.rect(surface, (30, 35, 45),
                    (panel_x + 85, label_y + 1, panel_w - 95, 8), border_radius=3)
                if bar_fill > 0:
                    pygame.draw.rect(surface, col if i == direction else (50, 60, 70),
                        (panel_x + 85, label_y + 1, bar_fill, 8), border_radius=3)

                prob_str = self.font_s.render(f"{prob:.2f}", True, (180, 180, 180))
                surface.blit(prob_str, (panel_x + panel_w - 38, label_y))

                label_y += 17

        buf_surf = pygame.Surface((200, 60), pygame.SRCALPHA)
        buf_surf.fill((10, 15, 25, 160))
        surface.blit(buf_surf, (10, h - 70))

        buf_label = self.font_s.render("Frame Buffer:", True, (180, 180, 200))
        surface.blit(buf_label, (15, h - 68))

        for i in range(SEQUENCE_LEN):
            filled = i < buffer_fill
            col = (0, 200, 100) if filled else (40, 50, 60)
            pygame.draw.rect(surface, col, (15 + i * 6, h - 52, 4, 18), border_radius=1)

        buf_count = self.font_s.render(f"{buffer_fill}/{SEQUENCE_LEN}", True, (200, 200, 200))
        surface.blit(buf_count, (15, h - 30))

        fps_text = self.font_s.render(f"FPS: {fps:.0f}", True, (150, 200, 150))
        surface.blit(fps_text, (w - 80, h - 20))

        if not hand_detected:
            no_hand_surf = pygame.Surface((250, 35), pygame.SRCALPHA)
            no_hand_surf.fill((180, 20, 20, 160))
            surface.blit(no_hand_surf, (w // 2 - 125, 10))
            warn = self.font_m.render("⚠ Không phát hiện bàn tay!", True, (255, 255, 100))
            surface.blit(warn, (w // 2 - 120, 15))

        guide = self.font_s.render("ESC: Thoát  |  R: Reset vị trí xe", True, (120, 120, 140))
        surface.blit(guide, (10, h - 18))


# ══════════════════════════════════════════════════════
#  MAIN GAME LOOP
# ══════════════════════════════════════════════════════
def main():
    print("\n" + "═" * 60)
    print("  GAME XE TĂNG T-59 - ĐIỀU KHIỂN BẰNG AI HYBRID CNN-LSTM")
    print("═" * 60)

    model, norm_min, norm_max = load_model_and_params()

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cam_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  ✓ Camera: {cam_w}×{cam_h}")

    pygame.init()
    pygame.display.set_caption("Tank T-59 AI Controller | BPC VN 304")
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    clock = pygame.time.Clock()

    try:
        font_large  = pygame.font.Font(None, 36) 
        font_medium = pygame.font.Font(None, 24)
        font_small  = pygame.font.Font(None, 16)
    except Exception:
        font_large  = pygame.font.SysFont("Arial", 28, bold=True)
        font_medium = pygame.font.SysFont("Arial", 18)
        font_small  = pygame.font.SysFont("Arial", 12)

    tank = Tank(WINDOW_W // 2, WINDOW_H // 2)
    hud  = HUD(font_large, font_medium, font_small)

    ai = AIPredictor(model, norm_min, norm_max)

    frame_buffer  = deque(maxlen=SEQUENCE_LEN)  
    current_dir   = 0            
    current_conf  = 0.0          
    current_probs = np.zeros(9)  
    hand_detected = False
    frame_count   = 0            
    fps           = 0.0

    # ── KHỞI TẠO BIẾN GAME CỔNG VÀ ĐIỂM SỐ ──
    MAX_SCORE_LIMIT = get_max_score()
    score = 0
    
    # Kích thước Cổng Dinh
    gate_w, gate_h = 80, 45
    gate_surface = create_gate_surface(gate_w, gate_h)

    def spawn_portal():
        """Sinh tọa độ Cổng Dinh ngẫu nhiên nằm gọn trong khung hình"""
        px = random.randint(50, WINDOW_W - 250 - gate_w)
        py = random.randint(50, WINDOW_H - 100 - gate_h)
        return px, py

    portal_x, portal_y = spawn_portal()

    print("  ✓ Game sẵn sàng! Giơ tay vào camera để điều khiển xe tăng.")
    print(f"  ✓ Giới hạn điểm tối đa hiện tại: {MAX_SCORE_LIMIT}")
    print("  ✓ ESC để thoát, R để reset vị trí xe.")
    print("═" * 60)

    running = True
    while running:
        frame_start = time.perf_counter()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    tank.x = WINDOW_W // 2
                    tank.y = WINDOW_H // 2
                    tank.trail.clear()
                    frame_buffer.clear()
                    score = 0 
                    portal_x, portal_y = spawn_portal()

        ret, cam_frame = cap.read()
        if not ret:
            cam_frame = np.zeros((cam_h, cam_w, 3), dtype=np.uint8)

        cam_frame = cv2.flip(cam_frame, 1)  

        rgb_frame = cv2.cvtColor(cam_frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = hands.process(rgb_frame)
        rgb_frame.flags.writeable = True

        hand_detected = results.multi_hand_landmarks is not None
        if hand_detected:
            lm = results.multi_hand_landmarks[0]
            coords = []
            for landmark in lm.landmark:
                coords.extend([landmark.x, landmark.y, landmark.z])
            landmarks = np.array(coords, dtype=np.float32)  
            frame_buffer.append(landmarks)

            mp_drawing.draw_landmarks(
                cam_frame,
                lm,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style(),
            )

        frame_count += 1
        if len(frame_buffer) == SEQUENCE_LEN and frame_count % PREDICT_EVERY == 0:
            ai.submit(np.array(frame_buffer))  

        result = ai.get_result()
        if result is not None:
            current_dir, current_conf, current_probs = result

        tank.update(current_dir)

        cam_rgb = cv2.cvtColor(cam_frame, cv2.COLOR_BGR2RGB)
        cam_surface = pygame.image.frombuffer(
            cam_rgb.tobytes(), (cam_w, cam_h), 'RGB'
        )
        cam_scaled = pygame.transform.scale(cam_surface, (WINDOW_W, WINDOW_H))

        dark_overlay = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
        dark_overlay.fill((0, 0, 0, 100))  
        cam_scaled.blit(dark_overlay, (0, 0))

        screen.blit(cam_scaled, (0, 0))

        # ══ VẼ CỔNG DINH ĐỘC LẬP VÀ XỬ LÝ TÔNG SẬP ════════════════════════
        gate_rect = pygame.Rect(portal_x, portal_y, gate_w, gate_h)
        
        # In thẳng cái Cổng Dinh lên màn hình
        screen.blit(gate_surface, (portal_x, portal_y))

        # Xử lý va chạm: Xe T-59 tông sập Cổng
        tank_hitbox = pygame.Rect(int(tank.x) - 24, int(tank.y) - 24, 48, 48)
        
        if tank_hitbox.colliderect(gate_rect):
            if score < MAX_SCORE_LIMIT:
                score += 1
                portal_x, portal_y = spawn_portal() 

        # ══ Hiển thị UI Điểm Số ══════════════════════════════════════════
        score_str = f"ĐIỂM: {score} / {MAX_SCORE_LIMIT}"
        score_color = (0, 255, 100) if score < MAX_SCORE_LIMIT else (255, 50, 50)
        score_text = font_large.render(score_str, True, score_color)
        
        score_bg = pygame.Surface((score_text.get_width() + 20, score_text.get_height() + 10), pygame.SRCALPHA)
        score_bg.fill((0, 0, 0, 150))
        bg_x = WINDOW_W // 2 - score_bg.get_width() // 2
        
        screen.blit(score_bg, (bg_x, 10))
        screen.blit(score_text, (bg_x + 10, 15))

        if score >= MAX_SCORE_LIMIT:
            win_text = font_medium.render("MAX SCORE ĐẠT ĐỈNH CỦA NĂM NAY!", True, (255, 200, 0))
            screen.blit(win_text, (WINDOW_W // 2 - win_text.get_width() // 2, 50))
        # ═════════════════════════════════════════════════════════════════

        tank.draw(screen)

        hud.draw(
            screen,
            current_dir,
            current_conf,
            current_probs,
            len(frame_buffer),
            fps,
            hand_detected,
        )

        title_surf = font_medium.render(
            "TANK T-59 CONTROLLER - AI CNN-LSTM",
            True, (200, 220, 255)
        )
        screen.blit(title_surf, (10, 8))

        pygame.display.flip()

        clock.tick(FPS_TARGET)
        elapsed = time.perf_counter() - frame_start
        fps = 1.0 / elapsed if elapsed > 0 else FPS_TARGET

    print("\n  Đang tắt game...")
    ai.stop()
    cap.release()
    hands.close()
    pygame.quit()
    print("  ✓ Đã tắt. Cảm ơn bạn đã chơi!")
    sys.exit(0)


if __name__ == "__main__":
    main()