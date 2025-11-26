import cv2
import numpy as np
import mindspore as ms
from mindspore import Tensor, load_checkpoint, load_param_into_net

# Import backbone dari file training
from train_model import CustomCNNBackbone

# ===============================
# 1. LOAD MODEL DARI CHECKPOINT
# ===============================
CKPT_PATH = "../03_models/checkpoints/ms-sbr-3_293.ckpt"

print("[INFO] Loading model backbone...")
net = CustomCNNBackbone(num_features=512)

print("[INFO] Loading checkpoint...")
param_dict = load_checkpoint(CKPT_PATH)
load_param_into_net(net, param_dict)

net.set_train(False)
print("[INFO] Model loaded successfully!")

# ===============================
# 2. BUKA KAMERA LAPTOP
# ===============================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("[ERROR] Webcam tidak bisa dibuka!")
    exit()

print("[INFO] Webcam berhasil dibuka. Tekan 'q' untuk keluar.")

# ===============================
# 3. LOOP INFERENCE
# ===============================
while True:
    ret, frame = cap.read()
    if not ret:
        continue

    # Preprocessing (sama seperti training)
    img = cv2.resize(frame, (112, 112))
    img = img.astype(np.float32)
    img = img / 255.0
    img = (img - 0.5) / 0.5
    img = img.transpose(2, 0, 1)      # HWC → CHW
    img = np.expand_dims(img, 0)      # (1,C,H,W)

    input_tensor = Tensor(img, ms.float32)

    # Jalankan inferensi
    embedding = net(input_tensor)

    print("Embedding shape:", embedding.shape)  # Harus (1, 512)

    # Tampilkan kamera
    cv2.imshow("ROVER Laptop Live Inference", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
