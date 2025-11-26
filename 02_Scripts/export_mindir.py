import mindspore as ms
from mindspore import load_checkpoint, load_param_into_net, export
import numpy as np

from train_model import CustomCNNBackbone   # <--- ini penting, sudah pakai nama baru

ckpt_path = "../03_models/checkpoints/ms-sbr-3_293.ckpt"  # boleh pakai ckpt mana saja yang kamu mau

print("[INFO] Loading model backbone...")
net = CustomCNNBackbone(num_features=512)

print("[INFO] Loading checkpoint...")
param_dict = load_checkpoint(ckpt_path)
load_param_into_net(net, param_dict)

net.set_train(False)

print("[INFO] Creating dummy input...")
dummy = ms.Tensor(np.zeros((1, 3, 112, 112)), ms.float32)

print("[INFO] Exporting to MINDIR...")
export(net, dummy, file_name="../03_models/rover_arcface", file_format="MINDIR")

print("[SUCCESS] Export complete! File saved as ../03_models/rover_arcface.mindir")
