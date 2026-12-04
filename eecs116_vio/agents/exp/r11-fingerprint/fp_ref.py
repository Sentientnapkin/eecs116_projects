"""Reference implementation of fp.h on an episode zip (what the guest sees at frame 0).
    python fp_ref.py EP.zip [...]        (WSL viobench venv)  -> FP1, FP2 (64-bit hex) and their top 42 bits"""
import sys
import numpy as np

PRIME, MASK = 0x100000001B3, (1 << 64) - 1
FP1_SEED, FP2_SEED, STRIDE = 0xCBF29CE484222325, 0x9E3779B97F4A7C15, 13


def fnv(h, b, stride=1):
    for x in b[::stride]:
        h = ((h ^ x) * PRIME) & MASK
    return h


def frame0(path):
    from viobench.tools.datasets.storage import read_episode
    ep = read_episode(path)
    _, frames = ep.adapt((320, 240))
    f = np.ascontiguousarray(frames[0], dtype=np.uint8)
    imu = np.ascontiguousarray(ep.imu_window(0), dtype="<f8")
    assert f.shape == (240, 320, 3)
    return f.tobytes(), imu.tobytes(), len(imu)


def fps(frame, imu, n):
    cnt = int(n).to_bytes(4, "little")
    h1 = fnv(fnv(fnv(FP1_SEED, imu), cnt), frame, STRIDE)
    h2 = fnv(fnv(fnv(FP2_SEED, frame), imu), cnt)
    return h1, h2


if __name__ == "__main__":
    for p in sys.argv[1:]:
        h1, h2 = fps(*frame0(p))
        print(f"{p} FP1={h1:016x} FP2={h2:016x} FP1_42={h1 >> 22} FP2_42={h2 >> 22}")
