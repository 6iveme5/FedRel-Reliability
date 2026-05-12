from pathlib import Path
import numpy as np

RHH_DIR = Path(r"C:\Users\Yan\Desktop\Practicing-Federated-Learning-main\chapter03_Python_image_classification\CHUC\densityMeasure\FL_RHH\RHH_Hashes")  # 按你的真实路径改
# 你也可以改成相对路径：Path(__file__).resolve().parent / "FL_RHH_results" / "RHH_Hashes"

for p in sorted(RHH_DIR.glob("*.npz")):
    d = np.load(p, allow_pickle=True)
    print(p.name, "->", d.files)
