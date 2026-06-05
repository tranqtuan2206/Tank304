"""
╔══════════════════════════════════════════════════════════════════╗
║    FILE 2: HUẤN LUYỆN MÔ HÌNH HYBRID CNN-LSTM                    ║
║    Dự án: Điều khiển xe tăng bằng cử chỉ tay                     ║
╚══════════════════════════════════════════════════════════════════╝

═══════════════════════════════════════════════════════════════════
  TẠI SAO PHẢI KẾT HỢP CNN VÀ LSTM? (KIẾN THỨC QUAN TRỌNG)
═══════════════════════════════════════════════════════════════════

  Bài toán: Mỗi sample là chuỗi 30 frames, mỗi frame có 63 tọa độ.
  Input shape: (30, 63) → 30 timestep, 63 features mỗi timestep.

  ┌─────────────────────────────────────────────────────────────┐
  │  VẤN ĐỀ 1: Quan hệ KHÔNG GIAN giữa 63 tọa độ trong 1 frame  │
  │                                                             │
  │  63 tọa độ = [x0,y0,z0, x1,y1,z1, ..., x20,y20,z20]         │
  │  Các điểm liền kề nhau trong vector 63 này THỰC SỰ là các   │
  │  khớp gần nhau trên bàn tay (đầu ngón tay, đốt ngón, v.v.)  │
  │  → CNN Conv1D có thể học được mối quan hệ cục bộ này!       │
  │  → LSTM nếu xử lý thẳng 63 features sẽ miss thông tin này.  │
  └─────────────────────────────────────────────────────────────┘

  ┌─────────────────────────────────────────────────────────────┐
  │  VẤN ĐỀ 2: Quan hệ THỜI GIAN giữa 30 frames                 │
  │                                                             │
  │  Cử chỉ "Lên-Trái" khác "Đứng im" không chỉ ở vị trí tay,   │
  │  mà ở CÁCH tay chuyển động qua các frames. CNN không xử lý  │
  │  được chuỗi dài hạn, CNN chỉ nhìn được pattern cục bộ.      │
  │  → LSTM có memory (cell state) nên nhớ được frame trước đó  │
  │  đã như thế nào và ảnh hưởng đến dự đoán hiện tại.          │
  └─────────────────────────────────────────────────────────────┘

  KIẾN TRÚC HYBRID CNN-LSTM (Pipeline xử lý):
  ─────────────────────────────────────────────────────────────
  Input (30, 63)
      │
      ▼ Reshape → (30, 63, 1)   [thêm chiều "channel" cho Conv1D]
      │
      ▼ TimeDistributed(Conv1D) × 2  [CNN áp dụng cho từng frame]
        → Mỗi trong 30 frame, Conv1D học pattern tọa độ cục bộ
        → Output: (30, reduced_features)  [compressed spatial repr.]
      │
      ▼ TimeDistributed(Flatten)  [flatten mỗi frame thành 1D vector]
      │
      ▼ LSTM(128) → LSTM(64)     [học temporal pattern qua 30 frames]
        → "Frame này tay đang ở đây, frame trước ở đó → đang di chuyển"
      │
      ▼ Dense → Softmax(9)       [phân loại 9 hướng]
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, LSTM, Dense, Dropout,
    BatchNormalization, Flatten, Reshape, TimeDistributed
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam

# ══════════════════════════════════════════════════════
#  CẤU HÌNH
# ══════════════════════════════════════════════════════
DATASET_DIR   = "dataset"
MODEL_PATH    = "hybrid_tank_model.h5"
SEQUENCE_LEN  = 30     # Số frame mỗi sample
NUM_FEATURES  = 63     # 21 landmarks × 3 (x, y, z)
NUM_CLASSES   = 9      # 9 hướng điều khiển

# Hyperparameters
BATCH_SIZE    = 32
EPOCHS        = 100    # EarlyStopping sẽ dừng trước khi đến đây
LEARNING_RATE = 1e-3
TEST_SPLIT    = 0.15
VAL_SPLIT     = 0.15

# Mapping tên class theo thứ tự alphabet (sklearn LabelEncoder dùng này)
CLASS_NAMES = [
    "Dung_im", "Len", "Len_Phai", "Len_Trai",
    "Phai", "Trai", "Xuong", "Xuong_Phai", "Xuong_Trai"
]
# Tên hiển thị thân thiện hơn
CLASS_DISPLAY = {
    "Dung_im"    : "0 - Đứng im",
    "Len"        : "1 - Lên",
    "Phai"      : "2 - Phải",
    "Trai"       : "3 - Trái",
    "Xuong"       : "4 - Xuống",
    "Len_Trai"   : "5 - Lên-Trái",
    "Len_Phai"   : "6 - Lên-Phải",
    "Xuong_Trai" : "7 - Xuống-Trái",
    "Xuong_Phai" : "8 - Xuống-Phải",
}


# ══════════════════════════════════════════════════════
#  BƯỚC 1: TẢI DỮ LIỆU
# ══════════════════════════════════════════════════════
def load_dataset(dataset_dir: str):
    """
    Đọc toàn bộ file .npy từ thư mục dataset.
    
    Returns:
        X: np.ndarray shape (N, 30, 63)  - N samples
        y: np.ndarray shape (N,)          - label dạng số nguyên 0-8
        class_names: list[str]            - tên class theo thứ tự label
    """
    X, y_labels = [], []
    found_classes = []

    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        print(f"[LỖI] Không tìm thấy thư mục '{dataset_dir}'.")
        print("       Hãy chạy '1_thu_thap_data.py' trước!")
        sys.exit(1)

    print("\n═" * 35)
    print("  ĐANG TẢI DỮ LIỆU...")
    print("═" * 35)

    for class_dir in sorted(dataset_path.iterdir()):
        if not class_dir.is_dir():
            continue

        class_name = class_dir.name
        npy_files = list(class_dir.glob("*.npy"))

        if len(npy_files) == 0:
            print(f"  ⚠ Bỏ qua '{class_name}': không có file nào.")
            continue

        found_classes.append(class_name)
        count = 0
        for npy_file in npy_files:
            try:
                seq = np.load(str(npy_file))    # shape: (30, 63)

                # Validate shape
                if seq.shape != (SEQUENCE_LEN, NUM_FEATURES):
                    print(f"  ⚠ Bỏ qua {npy_file.name}: shape {seq.shape} không hợp lệ")
                    continue

                X.append(seq)
                y_labels.append(class_name)
                count += 1

            except Exception as e:
                print(f"  ⚠ Lỗi đọc {npy_file.name}: {e}")

        print(f"  ✓ {class_name:<15}: {count:>4} samples")

    if len(X) == 0:
        print("[LỖI] Không có dữ liệu hợp lệ nào. Kiểm tra lại dataset!")
        sys.exit(1)

    # Encode label string → integer
    le = LabelEncoder()
    le.fit(sorted(found_classes))
    y_encoded = le.transform(y_labels)  # vd: "Dung_im" → 0, "Len" → 1, ...

    X = np.array(X, dtype=np.float32)  # shape: (N, 30, 63)
    y = np.array(y_encoded, dtype=np.int32)

    print(f"\n  Tổng cộng : {len(X)} samples, {len(found_classes)} classes")
    print(f"  X.shape   : {X.shape}  (samples, timesteps, features)")
    print(f"  Mapping   : {dict(zip(le.classes_, le.transform(le.classes_)))}")

    return X, y, list(le.classes_)


# ══════════════════════════════════════════════════════
#  BƯỚC 2: TIỀN XỬ LÝ DỮ LIỆU
# ══════════════════════════════════════════════════════
def preprocess(X, y, num_classes):
    """
    Chuẩn hóa và chia train/val/test.
    
    Normalize X về [-1, 1] trên từng feature:
    - Tọa độ x, y đã ở [0,1] nhờ MediaPipe
    - Tọa độ z âm/dương → cần chuẩn hóa để ổn định gradient
    """
    # Chuẩn hóa: đưa về [-1, 1] theo toàn bộ dataset
    # (không dùng MinMaxScaler để tránh data leakage)
    X_min = X.min(axis=(0, 1), keepdims=True)   # shape: (1, 1, 63)
    X_max = X.max(axis=(0, 1), keepdims=True)
    X_norm = 2.0 * (X - X_min) / (X_max - X_min + 1e-8) - 1.0

    # Lưu normalization params để dùng lúc inference
    np.save("norm_params.npy", np.array([X_min.squeeze(), X_max.squeeze()]))

    # One-hot encode labels
    y_cat = to_categorical(y, num_classes=num_classes)

    # Chia dataset: 70% train, 15% val, 15% test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X_norm, y_cat, test_size=TEST_SPLIT, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=VAL_SPLIT / (1 - TEST_SPLIT),
        random_state=42, stratify=y_temp
    )

    print(f"\n  Train   : {X_train.shape[0]} samples")
    print(f"  Val     : {X_val.shape[0]} samples")
    print(f"  Test    : {X_test.shape[0]} samples")

    return X_train, X_val, X_test, y_train, y_val, y_test


# ══════════════════════════════════════════════════════
#  BƯỚC 3: XÂY DỰNG MÔ HÌNH HYBRID CNN-LSTM
# ══════════════════════════════════════════════════════
def build_hybrid_model(sequence_len, num_features, num_classes) -> tf.keras.Model:
    """
    Kiến trúc Hybrid CNN-LSTM:

    Input  : (batch, 30, 63)       ← chuỗi 30 frame, mỗi frame 63 tọa độ
    Reshape: (batch, 30, 63, 1)    ← thêm channel dimension cho Conv1D

    ┌── TimeDistributed wraps CNN ────────────────────────────────────┐
    │ Áp dụng CÙNG một mạng CNN nhỏ cho CỌA từng trong 30 timestep.   │
    │ TimeDistributed(X) = Apply X independently to each time step.   │
    │                                                                 │
    │ Conv1D(64, kernel=3) trên vector 63-dim:                        │
    │   Kernel trượt qua 3 tọa độ liên tiếp → học quan hệ             │
    │   giữa các khớp xương gần nhau (x,y,z của cùng 1 khớp, hoặc     │
    │   2 khớp liền kề trên bàn tay).                                 │
    └─────────────────────────────────────────────────────────────────┘

    ┌── LSTM xử lý chuỗi thời gian ───────────────────────────────────┐
    │ Sau CNN, mỗi timestep được đại diện bởi 1 vector đặc trưng.     │
    │ LSTM nhận chuỗi 30 vector này và học "câu chuyện" di chuyển:    │
    │   "frame 0: tay ở góc A → frame 5: tay ở góc B → ..."           │ 
    │   → Đây chính là mẫu cử chỉ (gesture pattern)!                  │
    └─────────────────────────────────────────────────────────────────┘
    """
    model = Sequential([
        # ── Stage 0: Reshape để CNN có thể xử lý ──────────────────
        # (batch, 30, 63) → (batch, 30, 63, 1)
        # Cần thêm chiều cuối để Conv1D hiểu là "1 channel"
        Reshape((sequence_len, num_features, 1),
                input_shape=(sequence_len, num_features)),

        # ── Stage 1: CNN trích xuất đặc trưng không gian ──────────
        # TimeDistributed: áp dụng layer bên trong cho mỗi trong 30 timestep
        # Conv1D(filters=64, kernel_size=3):
        #   → 64 bộ lọc, mỗi bộ lọc nhìn vào 3 tọa độ liên tiếp
        #   → Học được mối liên hệ giữa x,y,z của các khớp gần nhau
        TimeDistributed(
            Conv1D(filters=32, kernel_size=3, activation='relu', padding='same'),
            name="cnn_layer_1"
        ),
        TimeDistributed(BatchNormalization(), name="bn_1"),

        TimeDistributed(
            Conv1D(filters=64, kernel_size=3, activation='relu', padding='same'),
            name="cnn_layer_2"
        ),
        TimeDistributed(BatchNormalization(), name="bn_2"),

        # MaxPooling giảm chiều: 63 → 31 → giữ lại đặc trưng quan trọng
        TimeDistributed(
            MaxPooling1D(pool_size=2),
            name="pooling"
        ),
        TimeDistributed(Dropout(0.2), name="dropout_cnn"),

        # Flatten: convert feature map 2D → vector 1D cho mỗi timestep
        # (batch, 30, 31, 128) → (batch, 30, 3968)
        TimeDistributed(Flatten(), name="flatten"),

        # ── Stage 2: LSTM học chuỗi thời gian ─────────────────────
        # return_sequences=True: trả về output ở MỌI timestep
        # → cần thiết khi stack nhiều LSTM layers
        LSTM(units=64,
             return_sequences=True,  # Output: (batch, 30, 128)
             dropout=0.3,
             recurrent_dropout=0.1,
             name="lstm_1"),

        # LSTM thứ 2: return_sequences=False → chỉ lấy output của timestep cuối
        # Đây là "tóm tắt" của toàn bộ chuỗi 30 frames
        LSTM(units=32,
             return_sequences=False,  # Output: (batch, 64)
             dropout=0.3,
             recurrent_dropout=0.1,
             name="lstm_2"),

        # ── Stage 3: Phân loại ────────────────────────────────────
        Dense(64, activation='relu', name="dense_1"),
        BatchNormalization(name="bn_dense"),
        Dropout(0.3, name="dropout_dense"),

        # Softmax: output probability distribution cho 9 classes
        Dense(num_classes, activation='softmax', name="output"),
    ])

    return model


# ══════════════════════════════════════════════════════
#  BƯỚC 4: CALLBACKS
# ══════════════════════════════════════════════════════
def create_callbacks(model_path: str):
    """
    Tạo danh sách callbacks để kiểm soát quá trình training:
    
    - EarlyStopping: dừng khi val_accuracy không cải thiện sau 20 epoch
    - ModelCheckpoint: lưu model tốt nhất (theo val_accuracy) tự động
    - ReduceLROnPlateau: giảm learning rate khi training chậm hội tụ
    """
    return [
        EarlyStopping(
            monitor='val_accuracy',
            patience=20,              # Chờ 20 epoch không cải thiện → dừng
            restore_best_weights=True,  # Rollback về weights tốt nhất
            verbose=1,
            mode='max',
        ),
        ModelCheckpoint(
            filepath=model_path,
            monitor='val_accuracy',
            save_best_only=True,      # Chỉ lưu khi có cải thiện
            verbose=1,
            mode='max',
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,              # Giảm LR xuống còn 50%
            patience=8,              # Sau 8 epoch không cải thiện
            min_lr=1e-6,
            verbose=1,
        ),
    ]


# ══════════════════════════════════════════════════════
#  BƯỚC 5: VẼ BIỂU ĐỒ KẾT QUẢ
# ══════════════════════════════════════════════════════
def plot_training_history(history):
    """Vẽ biểu đồ Accuracy và Loss của quá trình training"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Hybrid CNN-LSTM Training History', fontsize=14, fontweight='bold')

    epochs_range = range(1, len(history.history['accuracy']) + 1)

    # Accuracy
    axes[0].plot(epochs_range, history.history['accuracy'],
                 'b-', linewidth=2, label='Train Accuracy')
    axes[0].plot(epochs_range, history.history['val_accuracy'],
                 'r--', linewidth=2, label='Val Accuracy')
    axes[0].set_title('Accuracy qua các Epoch')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1])

    # Loss
    axes[1].plot(epochs_range, history.history['loss'],
                 'b-', linewidth=2, label='Train Loss')
    axes[1].plot(epochs_range, history.history['val_loss'],
                 'r--', linewidth=2, label='Val Loss')
    axes[1].set_title('Loss qua các Epoch')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
    print("  ✓ Đã lưu biểu đồ: 'training_history.png'")
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names):
    """Vẽ Confusion Matrix trên tập test"""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)  # Normalize

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Confusion Matrix - Test Set', fontsize=13, fontweight='bold')

    display_labels = [CLASS_DISPLAY.get(n, n) for n in class_names]

    for ax, data, title, fmt in [
        (axes[0], cm,      'Số lượng tuyệt đối', 'd'),
        (axes[1], cm_norm, 'Tỉ lệ phần trăm',    '.2f'),
    ]:
        sns.heatmap(data, annot=True, fmt=fmt, cmap='Blues',
                    xticklabels=display_labels,
                    yticklabels=display_labels,
                    ax=ax, linewidths=0.5)
        ax.set_title(title)
        ax.set_ylabel('Nhãn thực tế')
        ax.set_xlabel('Nhãn dự đoán')
        ax.tick_params(axis='x', rotation=30)
        ax.tick_params(axis='y', rotation=0)

    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
    print("  ✓ Đã lưu confusion matrix: 'confusion_matrix.png'")
    plt.show()


# ══════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════
def main():
    print("\n" + "═" * 60)
    print("  HUẤN LUYỆN MÔ HÌNH HYBRID CNN-LSTM")
    print("  Xe tăng 8 hướng - Điều khiển bằng cử chỉ tay")
    print("═" * 60)

    # GPU check
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"  ✓ Phát hiện {len(gpus)} GPU: {[g.name for g in gpus]}")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    else:
        print("  ℹ Không có GPU, sử dụng CPU. Training có thể chậm hơn.")

    # ── Bước 1: Load data ──
    X, y, class_names = load_dataset(DATASET_DIR)
    actual_num_classes = len(class_names)

    # ── Bước 2: Preprocess ──
    X_train, X_val, X_test, y_train, y_val, y_test = preprocess(
        X, y, actual_num_classes
    )

    # ── Bước 3: Build model ──
    print("\n  Đang xây dựng kiến trúc Hybrid CNN-LSTM...")
    model = build_hybrid_model(SEQUENCE_LEN, NUM_FEATURES, actual_num_classes)

    optimizer = Adam(learning_rate=LEARNING_RATE, clipnorm=1.0)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # In tổng quan kiến trúc
    print()
    model.summary()
    print()

    # Tính số tham số
    total_params = model.count_params()
    print(f"  Tổng số tham số: {total_params:,}")

    # ── Bước 4: Train ──
    print(f"\n  Bắt đầu training (tối đa {EPOCHS} epochs, EarlyStopping patience=20)...")
    print("═" * 60)

    callbacks = create_callbacks(MODEL_PATH)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    # ── Bước 5: Đánh giá trên test set ──
    print("\n" + "═" * 60)
    print("  ĐÁNH GIÁ MÔ HÌNH TRÊN TEST SET")
    print("═" * 60)

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"  Test Loss     : {test_loss:.4f}")
    print(f"  Test Accuracy : {test_acc:.4f}  ({test_acc*100:.2f}%)")

    # Classification report chi tiết
    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = np.argmax(y_test, axis=1)

    display_names = [CLASS_DISPLAY.get(n, n) for n in class_names]
    print("\n  Classification Report:")
    print(classification_report(y_true, y_pred, target_names=display_names))

    # ── Bước 6: Vẽ biểu đồ ──
    print("  Đang vẽ biểu đồ...")
    plot_training_history(history)
    plot_confusion_matrix(y_true, y_pred, class_names)

    # ── Kết thúc ──
    print("\n" + "═" * 60)
    print(f"  ✓ Model đã được lưu: '{MODEL_PATH}'")
    print(f"  ✓ Norm params đã lưu: 'norm_params.npy'")
    print(f"  ✓ Biểu đồ đã lưu: 'training_history.png', 'confusion_matrix.png'")
    print(f"\n  Accuracy trên test: {test_acc*100:.2f}%")
    print(f"\n  Chạy 'Game_Tank_304.py' để chơi game!")
    print("═" * 60 + "\n")


if __name__ == "__main__":
    main()
