# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np

RHH_DIR = Path(__file__).resolve().parent  # 当前目录就是 RHH_Hashes

def unpack_hash_npz(npz_path: Path):
    d = np.load(str(npz_path), allow_pickle=True)
    hash_packed = d["hash_packed"]
    n_bits = int(d["n_bits"])
    n_samples = int(d["n_samples"])

    bitorder = d["bitorder"]
    if isinstance(bitorder, bytes):
        bitorder = bitorder.decode("utf-8")
    else:
        bitorder = str(bitorder)

    packed_flat = hash_packed.reshape(-1)
    bits = np.unpackbits(packed_flat, bitorder=bitorder)

    n_bits_padded = int(np.ceil(n_bits / 8) * 8)
    H = bits.reshape(n_samples, n_bits_padded)[:, :n_bits].astype(np.uint8)
    return H

out_dir = RHH_DIR / "extracted_hash"
out_dir.mkdir(parents=True, exist_ok=True)

# 提取每个 client 的 train hash
for p in sorted(RHH_DIR.glob("RHH_*_b256.npz")):
    if "TEST_SCORES" in p.name or "GLOBAL_TEST_SCORES" in p.name:
        continue
    if p.name == "global_scaler_stats.npz":
        continue

    d = np.load(str(p), allow_pickle=True)
    if "hash_packed" not in d.files:
        continue

    n_samples = int(d["n_samples"])
    H = unpack_hash_npz(p)

    print(
        f"{p.name} | samples = {n_samples} | H shape = {H.shape} | unique = {np.unique(H)}"
    )

    np.save(out_dir / f"{p.stem}_H.npy", H)
