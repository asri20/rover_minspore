import mindspore as ms
from mindspore import nn, ops, Tensor, context
from mindspore.dataset import transforms, vision
import mindspore.dataset as ds
import numpy as np
import os
import sys

# --- PENGATURAN KONTEKS: PERBAIKAN AKHIR ---
# Menggunakan PYNATIVE_MODE untuk menghindari bug kompilasi C++ yang menyebabkan crash.
context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU") 
# -----------------------------------


# --- 1. Model Backbone: Custom CNN Sederhana (CustomCNNBackbone) ---

class CustomCNNBackbone(nn.Cell):
    """
    Custom CNN sederhana sebagai Feature Extractor. 
    Menggantikan model bawaan (ResNet/MobileNetV2) yang gagal diimpor.
    """
    def __init__(self, num_features=512):
        super(CustomCNNBackbone, self).__init__()
        
        # Lapisan Konvolusi (Conv Layers)
        self.features = nn.SequentialCell([
            nn.Conv2d(3, 32, kernel_size=3, padding=1, pad_mode='pad', has_bias=False), 
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, pad_mode='pad', has_bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), 
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1, pad_mode='pad', has_bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), 
        ])
        
        # Feature embedding layer
        self.output_layer = nn.SequentialCell([
            nn.AdaptiveAvgPool2d(output_size=1), 
            nn.Flatten(), 
            nn.Dense(128, num_features), 
            nn.BatchNorm1d(num_features)
        ])
        
    def construct(self, x):
        x = self.features(x)
        x = self.output_layer(x)
        return x


# --- 2. ArcFace Loss (Fungsi Kerugian yang Inovatif) ---

class ArcFaceLoss(nn.Cell):
    """Implementasi ArcFace Loss sebagai custom loss (menggunakan nn.Cell untuk stabilitas)."""
    def __init__(self, num_classes, embedding_size=512, s=64.0, m=0.50):
        super(ArcFaceLoss, self).__init__()
        self.num_classes = num_classes
        self.s = ms.Parameter(Tensor(s, ms.float32), requires_grad=False)
        self.m = Tensor(m, ms.float32) # PERBAIKAN: Harus Tensor untuk ops.cos
        self.cross_entropy = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean') # NN bawaan MindSpore

        # PERBAIKAN: Mengubah 0.0 dan 0.01 menjadi objek Tensor (mengatasi TypeError)
        min_val = Tensor(0.0, ms.float32)
        max_val = Tensor(0.01, ms.float32)
        
        self.weight = ms.Parameter(ops.uniform((embedding_size, num_classes), min_val, max_val))
        self.eps = 1e-6
        self.one_hot = ops.OneHot()
        
    def construct(self, input_embedding, label):
        # NORMALISASI (Perbaikan: Mengatasi RuntimeError keepdims)
        square_sum_embedding = ops.sum(ops.square(input_embedding), 1)
        expanded_sum_embedding = ops.expand_dims(square_sum_embedding, 1)
        norm_embedding = ops.div(input_embedding, ops.sqrt(expanded_sum_embedding + self.eps))
        
        square_sum_weight = ops.sum(ops.square(self.weight), 0)
        expanded_sum_weight = ops.expand_dims(square_sum_weight, 0)
        norm_weight = ops.div(self.weight, ops.sqrt(expanded_sum_weight + self.eps))

        # Hitung Cosine (ops.cos bekerja karena self.m adalah Tensor)
        cos_theta = ops.matmul(norm_embedding, norm_weight)
        
        # Terapkan Margin Sudut
        sin_theta = ops.sqrt(ops.square(1.0 - ops.square(cos_theta)) + self.eps)
        phi = cos_theta * ops.cos(self.m) - sin_theta * ops.sin(self.m)
        
        one_hot = self.one_hot(label, self.num_classes, Tensor(1.0, ms.float32), Tensor(0.0, ms.float32))
        output = one_hot * phi + (1.0 - one_hot) * cos_theta
        output *= self.s
        
        # Menggunakan nn.SoftmaxCrossEntropyWithLogits
        return self.cross_entropy(output, label)


# --- 3. MindSpore Dataset API Pipeline ---

def create_dataset(data_dir, batch_size=64):
    """Membuat MindSpore Dataset dari folder data yang sudah diselaraskan (aligned)."""
    # num_parallel_workers=1 untuk stabilitas CPU Windows
    dataset = ds.ImageFolderDataset(data_dir, shuffle=True, decode=True, num_parallel_workers=1)
    
    try:
        num_classes = len(dataset.get_class_indexing()) 
    except RuntimeError:
        print("ERROR: Dataset kosong atau struktur folder salah.")
        sys.exit(1)
    
    # Transformasi Gambar (Wajib: CWH dan Normalisasi)
    image_transforms = [
        vision.Resize((112, 112)),
        vision.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]), 
        vision.HWC2CHW() 
    ]
    
    label_transforms = transforms.TypeCast(ms.int32)

    dataset = dataset.map(operations=image_transforms, input_columns=["image"])
    dataset = dataset.map(operations=label_transforms, input_columns=["label"])

    # Batches (Menghilangkan Prefetch eksplisit yang menyebabkan AttributeError)
    dataset = dataset.batch(batch_size, drop_remainder=True)
    
    return dataset, num_classes


# --- 4. Fungsi Utama Pelatihan dan Loop ---

def train_arcface_model():
    """Mengatur dan Melatih Model ArcFace dengan data yang sudah di-aligned."""
    DATA_PATH = '../01_data/aligned/'
    
    print("Mempersiapkan Dataset MindSpore...")
    train_dataset, num_classes = create_dataset(DATA_PATH)
    
    if num_classes < 2:
        print("ERROR: Jumlah Identitas/Kelas harus lebih dari 1. Pastikan folder 'aligned' terisi.")
        return

    print(f"Total Identitas/Kelas ditemukan: {num_classes}")
    
    backbone = CustomCNNBackbone(num_features=512)
    loss_fn = ArcFaceLoss(num_classes=num_classes)
    
    # Learning Rate Schedule (VALUE ERROR SUDAH DIPERBAIKI)
    lr_steps = [1000, 2000, 3000] # Ukuran 3
    lr_values = [0.001, 0.0005, 0.0001] # Ukuran 3
    
    lr = nn.piecewise_constant_lr(lr_steps, lr_values)
    optimizer = nn.Adam(backbone.trainable_params(), learning_rate=lr)
    
    # Menggunakan nn.WithLossCell untuk mengikat model dan loss (karena ArcFaceLoss adalah nn.Cell)
    net_with_loss = nn.WithLossCell(backbone, loss_fn)
    model = ms.Model(net_with_loss, optimizer=optimizer) # Hapus loss_fn di sini

    
    EPOCHS = 50 
    config_ck = ms.CheckpointConfig(save_checkpoint_steps=train_dataset.get_dataset_size(), keep_checkpoint_max=5) 
    ckpoint_cb = ms.ModelCheckpoint(prefix="ms-sbr", directory="../03_models/checkpoints/", config=config_ck)
    
    print(f"\nMemulai Pelatihan MindSpore ({EPOCHS} epoch) di Target: {context.get_context('device_target')}...")
    
    # Pelatihan akan lambat di CPU, tapi ini untuk uji coba
    model.train(EPOCHS, train_dataset, callbacks=[ckpoint_cb])
    
    print("\nPelatihan MindSpore SELESAI. Model tersimpan di 03_models/checkpoints/")

if __name__ == '__main__':
    train_arcface_model()