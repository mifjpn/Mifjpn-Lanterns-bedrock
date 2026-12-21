from pathlib import Path
import numpy as np
from PIL import Image

from cls_lantern_solver import fbm_2d, height_to_normal_dx, save_pbr_triplet, write_json_nobom

Resample = getattr(Image, "Resampling", Image)

CLASSIC_LANTERNS = [
    ("lantern",      (0.19, 0.20, 0.23), (0.68, 0.52, 0.24), (1.00, 0.96, 0.74), (0.98, 0.50, 0.12), 109),
    ("soul_lantern", (0.18, 0.21, 0.25), (0.42, 0.58, 0.64), (0.82, 0.99, 1.00), (0.12, 0.74, 0.94), 157),
]


def synthesize_animated_flipbook_lantern_block_pbr(blocks_dir: Path, stem: str, iron_c, trim_c, core_c, edge_c, seed: int, res: int = 128, frames: int = 8):
    ux = np.linspace(0.0, 16.0, res, endpoint=False, dtype=np.float32)
    vy = np.linspace(0.0, 16.0, res, endpoint=False, dtype=np.float32)
    v, u = np.meshgrid(vy, ux, indexing="ij")
    xn, yn = u / 16.0, v / 16.0

    hammer = fbm_2d(xn * 24.0 + 1.1, yn * 24.0 + 2.3, octaves=4, seed=seed)
    ic = np.array(iron_c, dtype=np.float32) * (0.76 + 0.38 * hammer[..., None])
    tc = np.array(trim_c, dtype=np.float32) * (0.82 + 0.30 * hammer[..., None])

    in_hood = (u >= 1.0) & (u < 5.0) & (v >= 0.0) & (v < 2.0)
    in_body = (u >= 0.0) & (u < 6.0) & (v >= 2.0) & (v < 9.0)
    in_pane = (u >= 1.0) & (u < 5.0) & (v >= 3.0) & (v < 8.0)
    in_base = (u >= 0.0) & (u < 6.0) & (v >= 9.0) & (v < 15.0)
    in_base_inner = (u >= 1.3) & (u < 4.7) & (v >= 10.3) & (v < 13.7)

    in_mullion = in_pane & ((np.abs(u - 3.0) < 0.20) | (np.abs(v - 5.5) < 0.20))
    in_brass_trim = in_body & (~in_pane) & ((np.abs(v - 2.4) < 0.25) | (np.abs(v - 8.6) < 0.25))

    def _ring(vc: float):
        box = (u >= 11.0) & (u < 14.0) & (v >= vc) & (v < vc + 3.0)
        hole = (u >= 11.85) & (u < 13.15) & (v >= vc + 0.75) & (v < vc + 2.25)
        return box & (~hole)

    in_rings = _ring(0.5) | _ring(5.0) | _ring(9.5)
    alpha_mask = in_hood | in_body | in_base | in_rings

    gx = (u - 3.0) / 2.0
    gy = (v - 5.5) / 2.5
    cc = np.array(core_c, dtype=np.float32)
    ec = np.array(edge_c, dtype=np.float32)

    rgba_frames, norm_frames, mer_frames = [], [], []
    for f_idx in range(frames):
        ph = (2.0 * np.pi * f_idx) / frames
        sway_x = 0.14 * np.sin(ph)
        stretch_y = 1.0 + 0.11 * np.cos(ph * 2.0)
        pulse = 1.0 + 0.08 * np.sin(ph + 0.6)
        turb = fbm_2d(xn * 16.0 + np.cos(ph) * 0.6, yn * 20.0 + np.sin(ph) * 0.6, octaves=3, seed=seed + 41)

        fd = np.sqrt(((gx - sway_x * (0.5 - gy * 0.5)) * 0.94) ** 2 + (((gy - 0.15) / stretch_y) * 0.86) ** 2)
        ft = np.clip((1.14 - fd + (turb - 0.5) * 0.24) * pulse, 0.0, 1.0)

        pane_col = ec * (0.36 + 0.66 * ft[..., None]) + cc * np.power(ft, 2.1)[..., None] * 0.92
        glass_only = in_pane & (~in_mullion)

        rgb = np.zeros((res, res, 3), dtype=np.float32)
        rgb = np.where(alpha_mask[..., None], np.clip(ic, 0.0, 1.0), rgb)
        rgb = np.where(in_brass_trim[..., None], np.clip(tc, 0.0, 1.0), rgb)
        rgb = np.where(glass_only[..., None], np.clip(pane_col, 0.0, 1.0), rgb)
        rgb = np.where(in_mullion[..., None], np.clip(ic * 0.85 + ec * 0.18, 0.0, 1.0), rgb)
        rgb = np.where(in_base_inner[..., None], np.clip(ic * 0.72 + ec * 0.25 * pulse, 0.0, 1.0), rgb)

        h = np.where(alpha_mask, 0.58 + hammer * 0.14, 0.0)
        h = np.where(in_brass_trim, 0.74, h)
        h = np.where(glass_only, 0.36, h)
        h = np.where(in_mullion, 0.62, h)

        m_f = np.where(in_brass_trim, 240.0, np.where(glass_only, 16.0, np.where(alpha_mask, 228.0, 0.0)))
        e_f = np.where(glass_only, np.clip(142.0 + ft * 112.0, 128.0, 254.0), np.where(in_base_inner, 58.0, 0.0))
        r_f = np.where(in_brass_trim, 38.0, np.where(glass_only, 22.0, np.where(alpha_mask, 66.0 + (0.5 - hammer) * 18.0, 200.0)))

        rgba_frames.append(np.concatenate([np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8), np.where(alpha_mask, 255, 0).astype(np.uint8)[..., None]], axis=-1))
        norm_frames.append(height_to_normal_dx(h, strength=3.9))
        mer_frames.append(np.stack([
            np.clip(np.rint(m_f), 0, 255).astype(np.uint8),
            np.clip(np.rint(e_f), 0, 255).astype(np.uint8),
            np.clip(np.rint(r_f), 0, 255).astype(np.uint8),
            np.full((res, res), 255, dtype=np.uint8)
        ], axis=-1))

    save_pbr_triplet(
        blocks_dir, stem,
        np.concatenate(rgba_frames, axis=0),
        np.concatenate(norm_frames, axis=0),
        np.concatenate(mer_frames, axis=0)
    )


def synthesize_gothic_chain_and_items_pbr(blocks_dir: Path, items_dir: Path, res: int = 128):
    ux = np.linspace(0.0, 16.0, res, endpoint=False, dtype=np.float32)
    vy = np.linspace(0.0, 16.0, res, endpoint=False, dtype=np.float32)
    v, u = np.meshgrid(vy, ux, indexing="ij")
    hammer = fbm_2d((u / 16.0) * 24.0, (v / 16.0) * 24.0, octaves=4, seed=223)
    ic = np.array([0.20, 0.21, 0.24], dtype=np.float32) * (0.76 + 0.38 * hammer[..., None])

    for b_stem, offset in [("chain1", 0.0), ("chain2", 2.0)]:
        vs = (v + offset) % 4.0
        mask = (u >= 0.0) & (u < 3.0) & (~((u >= 0.85) & (u < 2.15) & (vs >= 0.85) & (vs < 3.15)))
        ed = np.minimum(np.abs((u % 3.0) - 1.5), 1.5) / 1.5
        sh = 0.68 + 0.44 * (1.0 - np.abs(ed - 0.55))
        rgb = np.where(mask[..., None], np.clip(ic * sh[..., None], 0.0, 1.0), 0.0)
        h = np.where(mask, 0.54 + sh * 0.24 + hammer * 0.10, 0.0)
        save_pbr_triplet(
            blocks_dir, b_stem,
            np.concatenate([np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8), np.where(mask, 255, 0).astype(np.uint8)[..., None]], axis=-1),
            height_to_normal_dx(h, strength=3.8),
            np.stack([np.where(mask, 230, 0).astype(np.uint8), np.zeros((res, res), dtype=np.uint8), np.where(mask, 64, 200).astype(np.uint8), np.full((res, res), 255, dtype=np.uint8)], axis=-1)
        )

    cx = u - 8.0
    imask = np.zeros((res, res), dtype=bool)
    ih = np.zeros((res, res), dtype=np.float32)
    for k, vc in enumerate([2.5, 5.5, 8.5, 11.5]):
        if k % 2 == 0:
            rg = (np.abs(cx) <= 2.1) & (np.abs(v - vc) <= 2.2) & (~((np.abs(cx) <= 0.9) & (np.abs(v - vc) <= 1.0)))
            imask |= rg
            ih = np.where(rg, 0.68 + hammer * 0.12, ih)
        else:
            br = (np.abs(cx) <= 0.95) & (np.abs(v - vc) <= 2.1)
            imask |= br
            ih = np.where(br, 0.82 + hammer * 0.10, ih)

    irgb = np.where(imask[..., None], np.clip(ic * (0.72 + 0.42 * ih[..., None]), 0.0, 1.0), 0.0)
    irgba = np.concatenate([np.clip(np.rint(irgb * 255.0), 0, 255).astype(np.uint8), np.where(imask, 255, 0).astype(np.uint8)[..., None]], axis=-1)
    inorm = height_to_normal_dx(ih, strength=4.0)
    imer = np.stack([np.where(imask, 230, 0).astype(np.uint8), np.zeros((res, res), dtype=np.uint8), np.where(imask, 64, 200).astype(np.uint8), np.full((res, res), 255, dtype=np.uint8)], axis=-1)
    for cid in ("chain", "iron_chain"):
        save_pbr_triplet(items_dir, cid, irgba, inorm, imer)

    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, res, dtype=np.float32), np.linspace(-1.0, 1.0, res, dtype=np.float32), indexing="ij")
    for lid, iron_c, trim_c, core_c, edge_c, seed in CLASSIC_LANTERNS:
        hm = fbm_2d((xx + 1.0) * 12.0, (yy + 1.0) * 12.0, octaves=4, seed=seed + 71)
        ic_l = np.array(iron_c, dtype=np.float32) * (0.78 + 0.36 * hm[..., None])
        tc_l = np.array(trim_c, dtype=np.float32) * (0.84 + 0.28 * hm[..., None])

        in_ring = (np.abs(xx) <= 0.14) & (yy >= -0.84) & (yy <= -0.58) & (~((np.abs(xx) <= 0.06) & (yy >= -0.76) & (yy <= -0.64)))
        in_spire = (np.abs(xx) <= (0.18 + np.clip((yy + 0.58) * 1.3, 0.0, 0.26))) & (yy >= -0.58) & (yy <= -0.34)
        in_body = (np.abs(xx) <= 0.42) & (yy >= -0.34) & (yy <= 0.54)
        in_trim = (np.abs(xx) <= 0.45) & ((np.abs(yy + 0.32) <= 0.045) | (np.abs(yy - 0.52) <= 0.045))
        in_foot = (np.abs(xx) <= 0.47) & (yy >= 0.54) & (yy <= 0.70)
        in_glass = (np.abs(xx) <= 0.30) & (yy >= -0.24) & (yy <= 0.46) & (np.abs(xx) >= 0.032) & (np.abs(yy - 0.11) >= 0.032)

        lmask = in_ring | in_spire | in_body | in_trim | in_foot
        fd = np.sqrt((xx / 0.28) ** 2 + ((yy - 0.12) / 0.33) ** 2)
        ft = np.clip(1.16 - fd, 0.0, 1.0)
        g_col = np.array(edge_c, dtype=np.float32) * (0.40 + 0.64 * ft[..., None]) + np.array(core_c, dtype=np.float32) * np.power(ft, 2.0)[..., None] * 0.92

        cyl = np.sqrt(np.clip(1.0 - (xx / 0.48) ** 2, 0.0, 1.0))
        lrgb = np.where(lmask[..., None], np.clip(ic_l * (0.66 + 0.44 * cyl[..., None]), 0.0, 1.0), 0.0)
        lrgb = np.where(in_trim[..., None], np.clip(tc_l * (0.72 + 0.40 * cyl[..., None]), 0.0, 1.0), lrgb)
        lrgb = np.where(in_glass[..., None], np.clip(g_col, 0.0, 1.0), lrgb)

        lh = np.where(lmask, 0.52 + cyl * 0.24 + hm * 0.10, 0.0)
        lh = np.where(in_trim, 0.76, lh)
        lh = np.where(in_glass, 0.36, lh)

        save_pbr_triplet(
            items_dir, lid,
            np.concatenate([np.clip(np.rint(lrgb * 255.0), 0, 255).astype(np.uint8), np.where(lmask, 255, 0).astype(np.uint8)[..., None]], axis=-1),
            height_to_normal_dx(lh, strength=4.0),
            np.stack([
                np.where(in_trim, 240, np.where(in_glass, 16, np.where(lmask, 228, 0))).astype(np.uint8),
                np.clip(np.rint(np.where(in_glass, 145.0 + ft * 108.0, 0.0)), 0, 255).astype(np.uint8),
                np.where(in_trim, 38, np.where(in_glass, 22, np.where(lmask, 64, 200))).astype(np.uint8),
                np.full((res, res), 255, dtype=np.uint8)
            ], axis=-1)
        )


def build_classic_gothic_3d_attachables(pack_root: Path):
    blocks_dir = pack_root / "textures" / "blocks"
    items_dir = pack_root / "textures" / "items"
    ent_tex_dir = pack_root / "textures" / "entity" / "mifjpn_classic_lanterns"
    models_dir = pack_root / "models" / "entity"
    anim_dir = pack_root / "animations"
    att_dir = pack_root / "attachables"

    for lid, ic, tc, cc, ec, seed in CLASSIC_LANTERNS:
        synthesize_animated_flipbook_lantern_block_pbr(blocks_dir, lid, ic, tc, cc, ec, seed, res=128, frames=8)

    write_json_nobom(pack_root / "textures" / "flipbook_textures.json", [
        {
            "flipbook_texture": "textures/blocks/lantern",
            "atlas_tile": "lantern",
            "ticks_per_frame": 3,
            "blend_frames": True
        },
        {
            "flipbook_texture": "textures/blocks/soul_lantern",
            "atlas_tile": "soul_lantern",
            "ticks_per_frame": 3,
            "blend_frames": True
        }
    ])

    synthesize_gothic_chain_and_items_pbr(blocks_dir, items_dir, res=128)

    write_json_nobom(models_dir / "mifjpn_classic_lantern.geo.json", {
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {
                "identifier": "geometry.mifjpn.classic_lantern",
                "texture_width": 64,
                "texture_height": 64,
                "visible_bounds_width": 2,
                "visible_bounds_height": 2,
                "visible_bounds_offset": [0, 0.4, 0]
            },
            "bones": [
                {"name": "root_item", "pivot": [0, 0, 0], "binding": "q.item_slot_to_bone_name(c.item_slot)"},
                {
                    "name": "top_shackle",
                    "parent": "root_item",
                    "pivot": [0.0, 10.6, 0.0],
                    "cubes": [
                        {"origin": [-1.1, 9.6, -0.4], "size": [2.2, 1.9, 0.8], "uv": [0, 0]}
                    ]
                },
                {
                    "name": "gothic_body",
                    "parent": "top_shackle",
                    "pivot": [0.0, 9.8, 0.0],
                    "cubes": [
                        {"origin": [-3.4,  0.0, -3.4],  "size": [6.8, 0.9,  6.8], "uv": [0, 0]},
                        {"origin": [-3.5,  0.8, -3.5],  "size": [7.0, 0.4,  7.0], "uv": [32, 32]},
                        {"origin": [-3.5,  6.5, -3.5],  "size": [7.0, 0.4,  7.0], "uv": [32, 32]},
                        {"origin": [-3.3,  6.8, -3.3],  "size": [6.6, 1.0,  6.6], "uv": [0, 0]},
                        {"origin": [-2.2,  7.7, -2.2],  "size": [4.4, 1.3,  4.4], "uv": [0, 0]},
                        {"origin": [-1.1,  8.9, -1.1],  "size": [2.2, 0.9,  2.2], "uv": [32, 32]},
                        {"origin": [-3.1,  1.2, -3.1],  "size": [0.8, 5.3,  0.8], "uv": [0, 0]},
                        {"origin": [ 2.3,  1.2, -3.1],  "size": [0.8, 5.3,  0.8], "uv": [0, 0]},
                        {"origin": [-3.1,  1.2,  2.3],  "size": [0.8, 5.3,  0.8], "uv": [0, 0]},
                        {"origin": [ 2.3,  1.2,  2.3],  "size": [0.8, 5.3,  0.8], "uv": [0, 0]},
                        {"origin": [-3.0,  3.6, -0.25], "size": [6.0, 0.45, 0.5], "uv": [0, 0]},
                        {"origin": [-0.25, 3.6, -3.0],  "size": [0.5, 0.45, 6.0], "uv": [0, 0]},
                        {"origin": [-2.5,  1.2, -2.5],  "size": [5.0, 5.3,  5.0], "uv": [32, 0]}
                    ]
                },
                {
                    "name": "wick_flame",
                    "parent": "gothic_body",
                    "pivot": [0.0, 2.8, 0.0],
                    "cubes": [
                        {"origin": [-1.05, 1.6, -1.05], "size": [2.1, 2.7, 2.1], "uv": [0, 32]}
                    ]
                }
            ]
        }]
    })

    write_json_nobom(models_dir / "mifjpn_classic_chain.geo.json", {
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {
                "identifier": "geometry.mifjpn.classic_chain",
                "texture_width": 64,
                "texture_height": 64,
                "visible_bounds_width": 2,
                "visible_bounds_height": 2,
                "visible_bounds_offset": [0, 0.4, 0]
            },
            "bones": [
                {"name": "root_item", "pivot": [0, 0, 0], "binding": "q.item_slot_to_bone_name(c.item_slot)"},
                {
                    "name": "forged_links",
                    "parent": "root_item",
                    "pivot": [0.0, 10.5, 0.0],
                    "cubes": [
                        {"origin": [-1.4,  8.2, -0.5],  "size": [0.85, 3.4,  1.0],  "uv": [0, 0]},
                        {"origin": [ 0.55, 8.2, -0.5],  "size": [0.85, 3.4,  1.0],  "uv": [0, 0]},
                        {"origin": [-1.4, 10.8, -0.5],  "size": [2.8,  0.85, 1.0],  "uv": [0, 0]},
                        {"origin": [-1.4,  8.0, -0.5],  "size": [2.8,  0.85, 1.0],  "uv": [0, 0]},
                        {"origin": [-0.5,  5.4, -1.4],  "size": [1.0,  3.4,  0.85], "uv": [0, 0]},
                        {"origin": [-0.5,  5.4,  0.55], "size": [1.0,  3.4,  0.85], "uv": [0, 0]},
                        {"origin": [-0.5,  8.0, -1.4],  "size": [1.0,  0.85, 2.8],  "uv": [0, 0]},
                        {"origin": [-0.5,  5.2, -1.4],  "size": [1.0,  0.85, 2.8],  "uv": [0, 0]},
                        {"origin": [-1.4,  2.6, -0.5],  "size": [0.85, 3.4,  1.0],  "uv": [0, 0]},
                        {"origin": [ 0.55, 2.6, -0.5],  "size": [0.85, 3.4,  1.0],  "uv": [0, 0]},
                        {"origin": [-1.4,  5.2, -0.5],  "size": [2.8,  0.85, 1.0],  "uv": [0, 0]},
                        {"origin": [-1.4,  2.4, -0.5],  "size": [2.8,  0.85, 1.0],  "uv": [0, 0]},
                        {"origin": [-0.5,  0.0, -1.4],  "size": [1.0,  3.1,  0.85], "uv": [0, 0]},
                        {"origin": [-0.5,  0.0,  0.55], "size": [1.0,  3.1,  0.85], "uv": [0, 0]},
                        {"origin": [-0.5,  2.3, -1.4],  "size": [1.0,  0.85, 2.8],  "uv": [0, 0]},
                        {"origin": [-0.5,  0.0, -1.4],  "size": [1.0,  0.85, 2.8],  "uv": [0, 0]}
                    ]
                }
            ]
        }]
    })

    write_json_nobom(anim_dir / "mifjpn_classic_lanterns.animation.json", {
        "format_version": "1.8.0",
        "animations": {
            "animation.mifjpn.classic_lantern.first_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [1.9, -3.3, -1.6],
                        "rotation": [8.0, -24.0, -4.0],
                        "scale": 0.70
                    },
                    "gothic_body": {
                        "rotation": [
                            "math.sin(q.life_time * 125.0) * 2.4",
                            "0.0",
                            "math.cos(q.life_time * 108.0) * 2.0"
                        ]
                    },
                    "wick_flame": {
                        "scale": [
                            "1.0 + math.sin(q.life_time * 540.0) * 0.08",
                            "1.0 + math.cos(q.life_time * 660.0) * 0.12",
                            "1.0 + math.sin(q.life_time * 540.0) * 0.08"
                        ]
                    }
                }
            },
            "animation.mifjpn.classic_lantern.third_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [0.0, -1.2, -1.8],
                        "rotation": [66.0, 4.0, 0.0],
                        "scale": 0.64
                    },
                    "gothic_body": {
                        "rotation": ["math.sin(q.life_time * 125.0) * 3.0", "0.0", "0.0"]
                    }
                }
            },
            "animation.mifjpn.classic_chain.first_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [1.8, -2.8, -1.6],
                        "rotation": [12.0, -22.0, -5.0],
                        "scale": 0.72
                    },
                    "forged_links": {
                        "rotation": ["math.sin(q.life_time * 135.0) * 2.0", "0.0", "math.cos(q.life_time * 115.0) * 1.6"]
                    }
                }
            },
            "animation.mifjpn.classic_chain.third_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [0.0, 0.8, -1.4],
                        "rotation": [72.0, 4.0, 0.0],
                        "scale": 0.64
                    }
                }
            }
        }
    })

    s = 64
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), indexing="ij")
    tl = (xx < 0.5) & (yy < 0.5)
    tr = (xx >= 0.5) & (yy < 0.5)
    bl = (xx < 0.5) & (yy >= 0.5)
    br = (xx >= 0.5) & (yy >= 0.5)

    for lid, ic, tc, cc, ec, seed in CLASSIC_LANTERNS:
        hm = fbm_2d(xx * 22.0, yy * 22.0, octaves=4, seed=seed + 301)
        i_arr = np.array(ic, dtype=np.float32) * (0.76 + 0.38 * hm[..., None])
        t_arr = np.array(tc, dtype=np.float32) * (0.82 + 0.30 * hm[..., None])
        c_arr, e_arr = np.array(cc, dtype=np.float32), np.array(ec, dtype=np.float32)

        gx, gy = np.abs((xx - 0.75) * 4.0), np.abs((yy - 0.25) * 4.0)
        gg = np.clip(1.15 - 0.55 * np.sqrt(gx * gx + gy * gy), 0.2, 1.0)
        glass_c = e_arr * (0.44 + 0.56 * gg[..., None]) + c_arr * (0.36 * gg[..., None])
        fl_c = c_arr * 0.92 + e_arr * 0.18

        a_rgb = np.zeros((s, s, 3), dtype=np.float32)
        a_rgb = np.where(tl[..., None], np.clip(i_arr, 0.0, 1.0), a_rgb)
        a_rgb = np.where(tr[..., None], np.clip(glass_c, 0.0, 1.0), a_rgb)
        a_rgb = np.where(bl[..., None], np.clip(fl_c, 0.0, 1.0), a_rgb)
        a_rgb = np.where(br[..., None], np.clip(t_arr, 0.0, 1.0), a_rgb)

        a_h = np.where(tl, 0.56 + hm * 0.14, np.where(br, 0.72 + hm * 0.08, 0.42))
        a_m = np.where(br, 240.0, np.where(tl, 228.0, 14.0)).astype(np.uint8)
        a_e = np.clip(np.rint(np.where(bl, 252.0, np.where(tr, 178.0 + gg * 64.0, 0.0))), 0, 255).astype(np.uint8)
        a_r = np.where(br, 38.0, np.where(tl, 64.0, 22.0)).astype(np.uint8)

        astem = f"classic3d_{lid}"
        save_pbr_triplet(
            ent_tex_dir, astem,
            np.concatenate([np.clip(np.rint(a_rgb * 255.0), 0, 255).astype(np.uint8), np.full((s, s, 1), 255, dtype=np.uint8)], axis=-1),
            height_to_normal_dx(a_h, strength=3.6),
            np.stack([a_m, a_e, a_r, np.full((s, s), 255, dtype=np.uint8)], axis=-1)
        )

        write_json_nobom(att_dir / f"{lid}.attachable.json", {
            "format_version": "1.10.0",
            "minecraft:attachable": {
                "description": {
                    "identifier": f"minecraft:{lid}",
                    "materials": {
                        "default": "entity_alphatest",
                        "enchanted": "entity_alphatest_glint"
                    },
                    "textures": {
                        "default": f"textures/entity/mifjpn_classic_lanterns/{astem}",
                        "enchanted": "textures/misc/enchanted_item_glint"
                    },
                    "geometry": {
                        "default": "geometry.mifjpn.classic_lantern"
                    },
                    "animations": {
                        "fp_hold": "animation.mifjpn.classic_lantern.first_person",
                        "tp_hold": "animation.mifjpn.classic_lantern.third_person"
                    },
                    "scripts": {
                        "animate": [
                            {"fp_hold": "c.is_first_person"},
                            {"tp_hold": "!c.is_first_person"}
                        ]
                    },
                    "render_controllers": ["controller.render.default"]
                }
            }
        })

    for cid in ("chain", "iron_chain"):
        write_json_nobom(att_dir / f"{cid}.attachable.json", {
            "format_version": "1.10.0",
            "minecraft:attachable": {
                "description": {
                    "identifier": f"minecraft:{cid}",
                    "materials": {
                        "default": "entity_alphatest",
                        "enchanted": "entity_alphatest_glint"
                    },
                    "textures": {
                        "default": "textures/entity/mifjpn_classic_lanterns/classic3d_lantern",
                        "enchanted": "textures/misc/enchanted_item_glint"
                    },
                    "geometry": {
                        "default": "geometry.mifjpn.classic_chain"
                    },
                    "animations": {
                        "fp_hold": "animation.mifjpn.classic_chain.first_person",
                        "tp_hold": "animation.mifjpn.classic_chain.third_person"
                    },
                    "scripts": {
                        "animate": [
                            {"fp_hold": "c.is_first_person"},
                            {"tp_hold": "!c.is_first_person"}
                        ]
                    },
                    "render_controllers": ["controller.render.default"]
                }
            }
        })


def build_pack_icon(pack_root: Path):
    items_dir = pack_root / "textures" / "items"
    res = 128
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, res, dtype=np.float32), np.linspace(-1.0, 1.0, res, dtype=np.float32), indexing="ij")
    r = np.sqrt(xx * xx + yy * yy)

    bg = (
        np.array([0.05, 0.06, 0.09], np.float32) * (1.0 - np.clip(r * 0.55, 0.0, 0.74))[..., None]
        + np.array([0.52, 0.28, 0.10], np.float32) * np.exp(-((xx + 0.22) ** 2 + yy ** 2) * 2.5)[..., None] * 0.60
        + np.array([0.10, 0.46, 0.62], np.float32) * np.exp(-((xx - 0.24) ** 2 + yy ** 2) * 2.5)[..., None] * 0.56
    )
    border = ((np.abs(xx) > 0.92) | (np.abs(yy) > 0.92)) & ((np.abs(xx) < 0.97) & (np.abs(yy) < 0.97))
    bg = np.where(border[..., None], np.array([0.78, 0.62, 0.28], np.float32), bg)
    canvas = bg.copy()

    for fname, ang, sz, ox, oy in [
        ("chain.png",         0.0, 74, 27,  4),
        ("soul_lantern.png",  8.0, 82, 42, 28),
        ("lantern.png",      -8.0, 86,  4, 22),
    ]:
        im = Image.open(items_dir / fname).convert("RGBA").resize((sz, sz), Resample.LANCZOS).rotate(ang, resample=Resample.BICUBIC)
        sp = np.array(im, dtype=np.float32) / 255.0
        fg_a = sp[..., 3:4]
        sub = canvas[oy:oy + sz, ox:ox + sz]
        canvas[oy:oy + sz, ox:ox + sz] = sub * (1.0 - fg_a) + sp[..., :3] * fg_a

    u8 = np.concatenate([np.clip(np.rint(np.clip(canvas, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8), np.full((res, res, 1), 255, dtype=np.uint8)], axis=-1)
    Image.fromarray(u8).save(pack_root / "pack_icon.png", format="PNG", compress_level=5)