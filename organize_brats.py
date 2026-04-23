import os
import shutil

# ===================== 你的路径（已按你实际情况改好）=====================
RAW_DATA = r"D:\Resvit-ShuJu\MICCAI_BraTS2020_TrainingData"
TRAIN_A = r"D:\ResViT4.23\data\BraTS2020\trainA"
TRAIN_B = r"D:\ResViT4.23\data\BraTS2020\trainB"

# 只使用前 20 个患者（可修改）
USE_PATIENTS = 20
# =======================================================================

# 1. 先确保trainA和trainB文件夹存在
os.makedirs(TRAIN_A, exist_ok=True)
os.makedirs(TRAIN_B, exist_ok=True)

# 2. 获取所有患者文件夹
patients = [p for p in os.listdir(RAW_DATA) if p.startswith("BraTS20_Training_")]
patients.sort()
patients = patients[:USE_PATIENTS]

print(f"✅ 准备复制前 {len(patients)} 个患者数据\n")

# 3. 复制文件
for i, pid in enumerate(patients):
    print(f"[{i+1}/{USE_PATIENTS}] 处理患者: {pid}")
    patient_dir = os.path.join(RAW_DATA, pid)

    # trainA: 复制 t1, t1ce, t2
    for modal in ["t1.nii", "t1ce.nii", "t2.nii"]:
        src = os.path.join(patient_dir, f"{pid}_{modal}")
        dst = os.path.join(TRAIN_A, f"{pid}_{modal}")
        if os.path.exists(src):
            shutil.copy(src, dst)
            print(f"  已复制: {os.path.basename(src)} -> trainA")

    # trainB: 复制 flair
    flair_src = os.path.join(patient_dir, f"{pid}_flair.nii")
    flair_dst = os.path.join(TRAIN_B, f"{pid}_flair.nii")
    if os.path.exists(flair_src):
        shutil.copy(flair_src, flair_dst)
        print(f"  已复制: {os.path.basename(flair_src)} -> trainB")

print("\n🎉 数据复制完成！现在trainA和trainB里已经有数据了！")