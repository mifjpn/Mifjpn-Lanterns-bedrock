import json
from pathlib import Path
import numpy as np
from PIL import Image


def write_json_nobom(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def make_gauss_kernel_1d(sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return np.array([1.0], dtype=np.float32)
    r = max(1, int(np.ceil(sigma * 2.5)))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return (k / np.sum(k)).astype(np.float32)


def blur_2d_pad(arr: np.ndarray, sigma: float) -> np.ndarray:
    arr3 = np.atleast_3d(arr.astype(np.float32))
    kernel = make_gauss_kernel_1d(sigma)
    r = len(kernel) // 2
    if r == 0:
        return arr3
    h, w, c = arr3.shape
    px = np.pad(arr3, pad_width=((0, 0), (r, r), (0, 0)), mode="edge")
    ox = np.zeros((h, w, c), dtype=np.float32)
    for i, wt in enumerate(kernel):
        ox += wt * px[:, i:i + w, :]
    py = np.pad(ox, pad_width=((r, r), (0, 0), (0, 0)), mode="edge")
    oy = np.zeros((h, w, c), dtype=np.float32)
    for i, wt in enumerate(kernel):
        oy += wt * py[i:i + h, :, :]
    return oy


def hash2(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    n = (ix * 73856093) ^ (iy * 19349663) ^ (seed * 83492791)
    n = (n ^ (n >> 13)) * 1274126177
    n = (n ^ (n >> 16)) & 0x7FFFFFFF
    return n.astype(np.float32) / 2147483647.0


def value_noise_2d(x: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    xi = np.floor(x).astype(np.int64)
    yi = np.floor(y).astype(np.int64)
    xf = (x - np.floor(x)).astype(np.float32)
    yf = (y - np.floor(y)).astype(np.float32)
    u = xf * xf * (3.0 - 2.0 * xf)
    v = yf * yf * (3.0 - 2.0 * yf)
    c00, c10 = hash2(xi, yi, seed), hash2(xi + 1, yi, seed)
    c01, c11 = hash2(xi, yi + 1, seed), hash2(xi + 1, yi + 1, seed)
    return (c00 * (1.0 - u) + c10 * u) * (1.0 - v) + (c01 * (1.0 - u) + c11 * u) * v


def fbm_2d(x: np.ndarray, y: np.ndarray, octaves: int = 4, seed: int = 311) -> np.ndarray:
    val = np.zeros_like(x, dtype=np.float32)
    amp, freq = 0.5, 1.0
    for i in range(octaves):
        val += amp * value_noise_2d(x * freq, y * freq, seed + i * 37)
        freq *= 2.0
        amp *= 0.5
    return val


def height_to_normal_dx(height: np.ndarray, strength: float = 3.8) -> np.ndarray:
    h = blur_2d_pad(height[..., None], sigma=0.6)[..., 0]
    hp = np.pad(h, ((0, 0), (1, 1)), mode="edge")
    dx = (hp[:, 2:] - hp[:, :-2]) * 0.5
    vp = np.pad(h, ((1, 1), (0, 0)), mode="edge")
    dy = (vp[2:, :] - vp[:-2, :]) * 0.5
    nx = -dx * strength
    ny = dy * strength
    nz = np.ones_like(h, dtype=np.float32)
    inv = 1.0 / np.sqrt(np.maximum(nx * nx + ny * ny + nz * nz, 1e-8))
    n_rgb = np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1)
    u8 = np.clip(np.rint(n_rgb * 255.0), 0, 255).astype(np.uint8)
    return np.concatenate([u8, np.full((*h.shape, 1), 255, dtype=np.uint8)], axis=-1)


def save_pbr_triplet(out_dir: Path, stem: str, rgba: np.ndarray, norm: np.ndarray, mer: np.ndarray):
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba).save(out_dir / f"{stem}.png", format="PNG", compress_level=5)
    Image.fromarray(norm).save(out_dir / f"{stem}_normal.png", format="PNG", compress_level=5)
    Image.fromarray(mer).save(out_dir / f"{stem}_mer.png", format="PNG", compress_level=5)
    write_json_nobom(out_dir / f"{stem}.texture_set.json", {
        "format_version": "1.16.100",
        "minecraft:texture_set": {
            "color": stem,
            "metalness_emissive_roughness": f"{stem}_mer",
            "normal": f"{stem}_normal"
        }
    })