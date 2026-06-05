"""
╔══════════════════════════════════════════════════════════════════╗
║       FILE 1: THU THẬP DỮ LIỆU CHUỖI THỜI GIAN (SEQUENCE)      ║
║       Dự án: Điều khiển xe tăng bằng cử chỉ tay (CNN-LSTM)      ║
╚══════════════════════════════════════════════════════════════════╝

Tại sao cần thu thập dạng SEQUENCE (chuỗi) thay vì ảnh đơn lẻ?
─────────────────────────────────────────────────────────────────
• Mạng LSTM cần dữ liệu theo thời gian. Một cử chỉ tay không phải
  là một khoảnh khắc tĩnh, mà là một "chuyển động" qua nhiều frame.
• Ví dụ: "Lên-Trái" khác "Đứng im" không chỉ ở VỊ TRÍ tay, mà
  còn ở cách tay DI CHUYỂN qua các frame liên tiếp.
• Mỗi sample = chuỗi 30 frame liên tiếp → shape (30, 63)
  30 frames ≈ 1 giây ở 30fps → đủ để capture 1 cử chỉ có ý nghĩa.
"""

import cv2
import mediapipe as mp
import numpy as np
import os
import time
from collections import deque

# ══════════════════════════════════════════════════════
#  CẤU HÌNH (thay đổi tại đây nếu cần)
# ══════════════════════════════════════════════════════
SEQUENCE_LENGTH = 30      # Số frame mỗi sample (30 frames ~ 1 giây)
MIN_SAMPLES_PER_CLASS = 80  # Mục tiêu tối thiểu mỗi class
DATASET_DIR = "dataset"   # Thư mục gốc lưu dữ liệu
COOLDOWN_FRAMES = 10      # Số frame "nghỉ" giữa 2 sample liên tiếp

# Mapping: phím số → tên class
CLASSES = {
    0: "Dung_im",       # Bàn tay để yên (không cử động)
    1: "Len",           # Tiến thẳng
    2: "Xuong",         # Lùi thẳng
    3: "Trai",          # Rẽ trái
    4: "Phai",          # Rẽ phải
    5: "Len_Trai",      # Tiến chéo trái
    6: "Len_Phai",      # Tiến chéo phải
    7: "Xuong_Trai",    # Lùi chéo trái
    8: "Xuong_Phai",    # Lùi chéo phải
}

# Màu hiển thị cho từng class trên màn hình
CLASS_COLORS = {
    0: (150, 150, 150),  # Xám - đứng im
    1: (0, 255, 0),      # Xanh lá - lên
    2: (0, 0, 255),      # Đỏ - xuống
    3: (255, 165, 0),    # Cam - trái
    4: (255, 255, 0),    # Vàng - phải
    5: (0, 255, 128),    # Xanh ngọc - lên trái
    6: (128, 255, 0),    # Xanh vàng - lên phải
    7: (0, 128, 255),    # Xanh dương nhạt - xuống trái
    8: (255, 0, 128),    # Hồng - xuống phải
}


def setup_directories():
    """Tạo cấu trúc thư mục dataset nếu chưa tồn tại"""
    for class_name in CLASSES.values():
        path = os.path.join(DATASET_DIR, class_name)
        os.makedirs(path, exist_ok=True)
    print(f"✓ Đã chuẩn bị thư mục dataset tại: '{DATASET_DIR}/'")


def count_samples(class_name: str) -> int:
    """Đếm số sample đã có của một class"""
    path = os.path.join(DATASET_DIR, class_name)
    if not os.path.exists(path):
        return 0
    return len([f for f in os.listdir(path) if f.endswith('.npy')])


def save_sequence(class_idx: int, frame_buffer: list) -> str:
    """
    Lưu một chuỗi 30 frame thành file .npy
    
    Args:
        class_idx: Index của class (0-8)
        frame_buffer: Danh sách 30 vector tọa độ, mỗi vector shape (63,)
    
    Returns:
        Đường dẫn file đã lưu
    
    Shape mỗi file: (30, 63) → 30 timestep × 63 tọa độ
    """
    class_name = CLASSES[class_idx]
    idx = count_samples(class_name)
    save_path = os.path.join(DATASET_DIR, class_name, f"seq_{idx:04d}.npy")

    # Stack list of (63,) thành array (30, 63)
    sequence_array = np.array(frame_buffer, dtype=np.float32)  # shape: (30, 63)
    np.save(save_path, sequence_array)
    return save_path


def extract_landmarks(results) -> np.ndarray | None:
    """
    Trích xuất 21 landmark từ kết quả MediaPipe → vector 63 chiều.
    
    MediaPipe trả về 21 điểm trên bàn tay (đầu ngón, khớp, cổ tay...).
    Mỗi điểm có 3 tọa độ (x, y, z) → tổng 21 × 3 = 63 giá trị.
    
    Tọa độ x, y được normalize về [0, 1] theo kích thước frame.
    Tọa độ z là độ sâu tương đối (tay gần/xa camera).
    
    Returns:
        np.ndarray shape (63,) hoặc None nếu không phát hiện được tay
    """
    if results.multi_hand_landmarks:
        landmarks = results.multi_hand_landmarks[0]  # Chỉ lấy bàn tay thứ nhất
        coords = []
        for lm in landmarks.landmark:
            coords.extend([lm.x, lm.y, lm.z])  # Append cả 3 tọa độ
        return np.array(coords, dtype=np.float32)  # shape: (63,)
    return None


def draw_ui(frame, recording, current_class, frame_buffer, cooldown):
    """Vẽ toàn bộ giao diện hướng dẫn lên frame"""
    h, w = frame.shape[:2]

    # ── Panel trái: danh sách class và số lượng sample ──
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (230, h), (20, 20, 30), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    cv2.putText(frame, "DATASET PROGRESS", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 255), 1)
    cv2.line(frame, (8, 28), (222, 28), (80, 80, 120), 1)

    for i, (cls_id, cls_name) in enumerate(CLASSES.items()):
        count = count_samples(cls_name)
        progress = min(count / MIN_SAMPLES_PER_CLASS, 1.0)

        y = 45 + i * 42
        color = CLASS_COLORS[cls_id]

        # Tên class
        label = f"[{cls_id}] {cls_name.replace('_', ' ')}"
        cv2.putText(frame, label, (8, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
        # Số lượng
        cv2.putText(frame, f"{count}/{MIN_SAMPLES_PER_CLASS}", (155, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

        # Thanh tiến độ
        bar_w = int(progress * 190)
        cv2.rectangle(frame, (8, y + 4), (200, y + 12), (50, 50, 60), -1)
        if bar_w > 0:
            bar_color = (0, 200, 100) if progress < 1.0 else (0, 255, 50)
            cv2.rectangle(frame, (8, y + 4), (8 + bar_w, y + 12), bar_color, -1)

    # ── Panel dưới: trạng thái hiện tại ──
    if recording and current_class is not None:
        cls_name = CLASSES[current_class]
        color = CLASS_COLORS[current_class]
        buf_len = len(frame_buffer)

        # Background đỏ nhấp nháy khi đang ghi
        rec_overlay = frame.copy()
        cv2.rectangle(rec_overlay, (230, h - 70), (w, h), (50, 0, 0), -1)
        cv2.addWeighted(rec_overlay, 0.6, frame, 0.4, 0, frame)

        # Chữ trạng thái
        cv2.putText(frame, f"● GHI: [{current_class}] {cls_name.replace('_', ' ')}",
                    (238, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 80, 255), 2)

        # Thanh tiến độ frame
        bar_total = w - 240
        bar_filled = int((buf_len / SEQUENCE_LENGTH) * bar_total)
        cv2.rectangle(frame, (238, h - 30), (w - 10, h - 15), (60, 60, 60), -1)
        if bar_filled > 0:
            cv2.rectangle(frame, (238, h - 30), (238 + bar_filled, h - 15), color, -1)
        cv2.putText(frame, f"{buf_len}/{SEQUENCE_LENGTH} frames",
                    (238, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    elif cooldown > 0:
        cv2.putText(frame, f"Nghỉ... ({cooldown})",
                    (w // 2 - 60, h - 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 200, 200), 2)
    else:
        cv2.putText(frame, "Giữ phím 0-8 để ghi cử chỉ  |  Q: Thoát",
                    (238, h - 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (180, 180, 180), 1)

    return frame


def main():
    setup_directories()

    # ── Khởi tạo MediaPipe ──
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,              # Chỉ cần 1 bàn tay
        min_detection_confidence=0.7,  # Độ tin cậy phát hiện tối thiểu
        min_tracking_confidence=0.6,  # Độ tin cậy tracking tối thiểu
    )

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # ── State machine ──
    recording = False
    current_class = None
    frame_buffer = []      # Tích lũy frames trong khi giữ phím
    cooldown = 0           # Đếm ngược sau khi lưu 1 sample
    saved_count = 0        # Tổng số sample đã lưu trong session này

    print("\n" + "═" * 60)
    print("  THU THẬP DỮ LIỆU CHO MÔ HÌNH HYBRID CNN-LSTM")
    print("═" * 60)
    print("  • Giữ phím 0-8 → ghi chuỗi cử chỉ")
    print("  • Thả phím → tự động lưu sample")
    print(f"  • Mỗi sample = {SEQUENCE_LENGTH} frames liên tiếp")
    print("  • Nhấn 'Q' để thoát")
    print("═" * 60 + "\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Lật ngang (mirror) để trực quan hơn
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ── Xử lý MediaPipe ──
        rgb_frame.flags.writeable = False
        results = hands.process(rgb_frame)
        rgb_frame.flags.writeable = True

        # Vẽ skeleton bàn tay nếu phát hiện được
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )

        # ── Đọc phím ──
        # waitKey(1) trả về -1 nếu không có phím, trả về mã ASCII nếu có.
        # Khi GIỮ phím, mỗi frame sẽ tiếp tục nhận được mã phím đó.
        key = cv2.waitKey(1) & 0xFF
        key_pressed = None
        if ord('0') <= key <= ord('8'):
            key_pressed = int(chr(key))

        # ── Logic thu thập ──
        if cooldown > 0:
            # Đang trong thời gian "nghỉ" giữa 2 sample
            cooldown -= 1
            recording = False

        elif key_pressed is not None:
            # ĐANG GIỮ PHÍM → ghi nhận frame
            if not recording:
                # Bắt đầu ghi mới
                recording = True
                current_class = key_pressed
                frame_buffer = []
                print(f"  ◉ Bắt đầu ghi [{current_class}] {CLASSES[current_class]}...")

            # Trích xuất tọa độ và thêm vào buffer
            landmarks = extract_landmarks(results)
            if landmarks is not None:
                frame_buffer.append(landmarks)

                # Khi đủ 30 frames → lưu và reset để có thể thu tiếp
                if len(frame_buffer) == SEQUENCE_LENGTH:
                    save_path = save_sequence(current_class, frame_buffer)
                    saved_count += 1
                    total = count_samples(CLASSES[current_class])
                    print(f"  ✓ Đã lưu sample #{total:03d} → {save_path} "
                          f"(session: {saved_count})")
                    frame_buffer = []   # Reset buffer, giữ phím tiếp để ghi sample mới
                    cooldown = COOLDOWN_FRAMES  # Nghỉ ngắn tránh sample bị trùng lặp

        else:
            # THẢ PHÍM
            if recording and len(frame_buffer) > 0:
                # Lưu nếu còn dữ liệu chưa đủ 30 frame (ưu tiên không bỏ phí)
                if len(frame_buffer) >= 15:
                    # Pad bằng frame cuối nếu thiếu
                    while len(frame_buffer) < SEQUENCE_LENGTH:
                        frame_buffer.append(frame_buffer[-1].copy())
                    save_path = save_sequence(current_class, frame_buffer)
                    saved_count += 1
                    print(f"  ✓ Đã lưu (pad) sample → {save_path}")

            recording = False
            current_class = None
            frame_buffer = []

        # ── Vẽ UI ──
        frame = draw_ui(frame, recording, current_class, frame_buffer, cooldown)

        cv2.imshow("Thu thap du lieu - CNN-LSTM Tank Controller", frame)

        if key == ord('q') or key == ord('Q'):
            break

    # ── Kết thúc ──
    cap.release()
    cv2.destroyAllWindows()
    hands.close()

    # Tổng kết
    print("\n" + "═" * 60)
    print(f"  Session kết thúc. Đã ghi {saved_count} sample mới.")
    print("  Tổng dữ liệu hiện có:")
    for cls_id, cls_name in CLASSES.items():
        count = count_samples(cls_name)
        status = "✓" if count >= MIN_SAMPLES_PER_CLASS else "⚠"
        print(f"    {status} [{cls_id}] {cls_name:<15} : {count:>4} samples")
    print("═" * 60)
    print("  Chạy '2_train_hybrid.py' để bắt đầu huấn luyện!")
    print("═" * 60 + "\n")


if __name__ == "__main__":
    main()
