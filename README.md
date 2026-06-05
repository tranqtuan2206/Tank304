# 🎮 Tank Controller - AI Hybrid CNN-LSTM
## Điều khiển xe tăng 8 hướng bằng cử chỉ tay

---

## 📦 Cài đặt thư viện

```bash
pip install opencv-python mediapipe numpy tensorflow pygame scikit-learn matplotlib seaborn
```

Nếu dùng GPU (khuyến nghị để train nhanh hơn):
```bash
pip install tensorflow-gpu
```

---

## 🚀 Quy trình chạy (theo thứ tự)

### Bước 1 — Thu thập dữ liệu
```bash
python 1_thu_thap_data.py
```
- Giơ tay vào camera
- Giữ phím **0–8** để ghi cử chỉ tương ứng
- Mục tiêu: **≥ 80 sample mỗi class** (tổng 9 class)
- Mỗi sample = 30 frames liên tiếp → shape `(30, 63)`

| Phím | Hướng        |
|------|-------------|
| 0    | Đứng im     |
| 1    | Lên         |
| 2    | Xuống       |
| 3    | Trái        |
| 4    | Phải        |
| 5    | Lên-Trái    |
| 6    | Lên-Phải    |
| 7    | Xuống-Trái  |
| 8    | Xuống-Phải  |

### Bước 2 — Huấn luyện mô hình
```bash
python 2_train_hybrid.py
```
- Đọc toàn bộ dataset
- Train Hybrid CNN-LSTM với EarlyStopping
- Output: `hybrid_tank_model.h5`, `norm_params.npy`, `training_history.png`

### Bước 3 — Chơi game
```bash
python Game_Tank_304.py
```
- Giơ tay → xe tăng di chuyển theo cử chỉ
- **ESC**: Thoát | **R**: Reset vị trí xe

---

## 🏗️ Kiến trúc mô hình

```
Input (30, 63)
    │
    ▼ Reshape → (30, 63, 1)
    │
    ▼ TimeDistributed(Conv1D 64) → BN
    ▼ TimeDistributed(Conv1D 128) → BN → MaxPool → Dropout
    ▼ TimeDistributed(Flatten)
    │
    ▼ LSTM(128, return_sequences=True) → Dropout
    ▼ LSTM(64) → Dropout
    │
    ▼ Dense(128) → BN → Dropout
    ▼ Dense(64) → Dropout
    ▼ Dense(9, softmax)
```

**Tại sao CNN + LSTM?**
- **Conv1D** (trên 63 tọa độ): học quan hệ không gian giữa các khớp tay trong từng frame
- **LSTM** (trên 30 frames): học quy luật chuyển động theo thời gian
- Kết hợp = nhận diện cả "hình dạng" lẫn "chuyển động"

---

## 📂 Cấu trúc thư mục

```
project/
├── 1_thu_thap_data.py
├── 2_train_hybrid.py
├── Game_Tank_304.py
├── dataset/
│   ├── Dung_im/     (seq_0000.npy, seq_0001.npy, ...)
│   ├── Len/
│   ├── Xuong/
│   └── ...
├── hybrid_tank_model.h5  (sau khi train)
└── norm_params.npy       (sau khi train)
```
