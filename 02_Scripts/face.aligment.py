import os
import cv2
import numpy as np
from tqdm import tqdm
import sys
from mtcnn.mtcnn import MTCNN 
import warnings
# Mengabaikan warning saat loading MTCNN/TensorFlow
warnings.filterwarnings("ignore", category=FutureWarning) 
warnings.filterwarnings("ignore", category=DeprecationWarning)

# --- PENTING: JALUR DATA FINAL ---
# GANTI JALUR INI DENGAN JALUR ABSOLUT SUBSET DATA ANDA YANG BENAR
RAW_DATA_DIR = '../01_data/raw/archive/dataset' 
# ----------------------------------

ALIGNED_DATA_DIR = '../01_data/aligned'
IMG_SIZE = 112

# Titik Patokan Wajah Referensi (STANDAR UNTUK FACE RECOGNITION)
REFERENCE_FACIAL_POINTS = np.array([
    [30.2946, 51.6963], [65.5318, 51.6963], [48.0252, 71.7366], 
    [33.5493, 92.3655], [62.7299, 92.3655]
], dtype=np.float32) * IMG_SIZE / 96.0 


def align_face(img, landmarks):
    """Menyelaraskan wajah berdasarkan 5 landmark dari MTCNN"""
    src_points = np.array([
        landmarks['left_eye'],
        landmarks['right_eye'],
        landmarks['nose'],
        landmarks['mouth_left'],
        landmarks['mouth_right']
    ], dtype=np.float32)

    M, _ = cv2.estimateAffinePartial2D(src_points, REFERENCE_FACIAL_POINTS)
    return cv2.warpAffine(img, M, (IMG_SIZE, IMG_SIZE), borderValue=0.0)

def process_dataset():
    if not os.path.exists(ALIGNED_DATA_DIR):
        os.makedirs(ALIGNED_DATA_DIR)

    if not os.path.exists(RAW_DATA_DIR):
        print(f"\n--- ERROR: Folder data mentah tidak ditemukan di jalur: {RAW_DATA_DIR} ---")
        sys.exit(1)

    try:
        detector = MTCNN()
    except Exception as e:
        print(f"ERROR: Gagal memuat model MTCNN. Detail: {e}")
        sys.exit(1)
    
    print("Memulai Pra-pemrosesan data (Face Alignment menggunakan MTCNN)...")
    
    identity_folders = os.listdir(RAW_DATA_DIR)
    valid_identity_folders = [f for f in identity_folders if os.path.isdir(os.path.join(RAW_DATA_DIR, f))]
    
    if not valid_identity_folders:
        print("\n--- ERROR: Folder data mentah kosong atau tidak berisi sub-folder ID. ---")
        sys.exit(1)

    for identity_folder in tqdm(valid_identity_folders, desc="Processing Identities"):
        identity_path = os.path.join(RAW_DATA_DIR, identity_folder)
        aligned_identity_path = os.path.join(ALIGNED_DATA_DIR, identity_folder)
        os.makedirs(aligned_identity_path, exist_ok=True)
        
        for filename in os.listdir(identity_path):
            if filename.lower().endswith(('.jpg', '.png', '.jpeg')):
                img_path = os.path.join(identity_path, filename)
                
                try:
                    img = cv2.imread(img_path)
                    if img is None: continue
                        
                    faces = detector.detect_faces(img)
                    
                    if faces:
                        first_face = faces[0]
                        landmarks = first_face['keypoints']
                        
                        aligned_face = align_face(img, landmarks)
                        output_path = os.path.join(aligned_identity_path, filename)
                        cv2.imwrite(output_path, aligned_face)
                        
                except Exception:
                    continue

    print("\nPra-pemrosesan SELESAI. Data siap di 01_data/aligned.")
    print(f"Total folder ID diproses: {len(valid_identity_folders)}")


if __name__ == '__main__':
    process_dataset()