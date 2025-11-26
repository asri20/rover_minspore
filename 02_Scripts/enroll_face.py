import os
import cv2
import numpy as np
import mindspore as ms
from mindspore import Tensor, load_checkpoint, load_param_into_net

from train_model import CustomCNNBackbone

CKPT_PATH = "../03_models/checkpoints/ms-sbr-3_293.ckpt"
FACE_CASCADE_PATH = "haarcascade_frontalface_default.xml"
IMG_SIZE = 112
DB_PATH = "../03_models/face_db.npz"   # database embedding

def preprocess_face(face_img):
    img = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32) / 255.0
    img = (img - 0.5) / 0.5
    img = img.transpose(2, 0, 1)
    img = np.expand_dims(img, 0)
    return Tensor(img, ms.float32)

def load_model():
    print("[INFO] Loading model backbone...")
    net = CustomCNNBackbone(num_features=512)
    print("[INFO] Loading checkpoint...")
    param_dict = load_checkpoint(CKPT_PATH)
    load_param_into_net(net, param_dict)
    net.set_train(False)
    print("[INFO] Model loaded successfully!")
    return net

def main():
    name = input("Masukkan ID/name untuk didaftarkan (misal: ASRI_003): ").strip()
    if not name:
        print("Nama tidak boleh kosong.")
        return

    net = load_model()
    face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Webcam tidak bisa dibuka!")
        return

    print("[INFO] Tekan 'c' untuk capture wajah (kumpulkan beberapa kali), 'q' untuk selesai.")

    embeddings = []

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        cv2.imshow("Enroll Face - Tekan 'c' untuk capture", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('c') and len(faces) > 0:
            # ambil wajah pertama
            (x, y, w, h) = faces[0]
            face_img = frame[y:y+h, x:x+w]
            input_tensor = preprocess_face(face_img)
            embedding = net(input_tensor).asnumpy().flatten()
            embeddings.append(embedding)
            print(f"[INFO] Capture ke-{len(embeddings)} disimpan.")

        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(embeddings) == 0:
        print("[WARN] Tidak ada embedding yang tersimpan.")
        return

    # rata-rata embedding untuk ID ini
    mean_emb = np.mean(embeddings, axis=0)

    # load database lama kalau ada
    if os.path.exists(DB_PATH):
        db = np.load(DB_PATH, allow_pickle=True)
        names = list(db["names"])
        embs = list(db["embeddings"])
    else:
        names = []
        embs = []

    names.append(name)
    embs.append(mean_emb)

    np.savez(DB_PATH, names=np.array(names, dtype=object), embeddings=np.array(embs))
    print(f"[SUCCESS] Embedding untuk '{name}' disimpan ke {DB_PATH}.")

if __name__ == "__main__":
    main()
