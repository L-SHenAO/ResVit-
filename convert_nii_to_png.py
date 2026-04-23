import os
import nibabel as nib
import numpy as np
from PIL import Image

# 你的路径（已自动填好）
RAW_DATA = r"D:\Resvit-ShuJu\MICCAI_BraTS2020_TrainingData"
OUT_A = r"D:\ResViT4.23\data\BraTS2020\trainA"
OUT_B = r"D:\ResViT4.23\data\BraTS2020\trainB"
USE_PATIENTS = 10  # 只用10个患者，更快

os.makedirs(OUT_A, exist_ok=True)
os.makedirs(OUT_B, exist_ok=True)


def convert_nii_to_png(nii_file, save_dir, prefix):
    img = nib.load(nii_file)
    data = img.get_fdata()
    data = (data - np.min(data)) / (np.max(data) - np.min(data) + 1e-8) * 255
    data = data.astype(np.uint8)

    # 只保存中间一层（最清晰，最常用）
    z_mid = data.shape[-1] // 2
    slice = data[:, :, z_mid]

    save_path = os.path.join(save_dir, f"{prefix}.png")
    Image.fromarray(slice).save(save_path)
    print(f"已保存：{save_path}")


# 开始处理
patients = sorted([p for p in os.listdir(RAW_DATA) if p.startswith("BraTS20")])[:USE_PATIENTS]

for pid in patients:
    folder = os.path.join(RAW_DATA, pid)

    # 输入 3 模态: t1, t1ce, t2 → 合成一张 3通道 PNG
    t1 = nib.load(os.path.join(folder, f"{pid}_t1.nii")).get_fdata()
    t1ce = nib.load(os.path.join(folder, f"{pid}_t1ce.nii")).get_fdata()
    t2 = nib.load(os.path.join(folder, f"{pid}_t2.nii")).get_fdata()
    flair = nib.load(os.path.join(folder, f"{pid}_flair.nii")).get_fdata()

    z = t1.shape[-1] // 2


    # 归一化
    def norm(x):
        return (x - x.min()) / (x.max() - x.min() + 1e-8) * 255


    t1 = norm(t1[:, :, z]).astype(np.uint8)
    t1ce = norm(t1ce[:, :, z]).astype(np.uint8)
    t2 = norm(t2[:, :, z]).astype(np.uint8)
    flair = norm(flair[:, :, z]).astype(np.uint8)

    # 合成 3 通道图 → trainA
    img_3ch = np.stack([t1, t1ce, t2], axis=-1)
    Image.fromarray(img_3ch).save(os.path.join(OUT_A, f"{pid}.png"))

    # flair → trainB
    Image.fromarray(flair).save(os.path.join(OUT_B, f"{pid}.png"))

print("✅ 全部转换完成！")