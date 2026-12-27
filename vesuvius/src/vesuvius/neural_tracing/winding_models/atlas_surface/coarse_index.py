"""Build 192³ crops at the next CT level from a block-held-out Atlas index."""
import argparse
import json
from pathlib import Path

import numpy as np
from vc_reader import Affine
from vc_reader.reader import open_group


def crop_origin(low, bounds, boxes, validation, side=192):
    """Keep the labelled half-size crop inside its larger context and respect the original split."""
    anchor = np.asarray(low) // 2
    start = np.clip(anchor - side // 4, 0, bounds - side)
    if validation:
        # The parent validation block must hold the entire enlarged crop.
        for lo, hi in boxes:
            hi = np.minimum(hi, bounds)
            if np.all(lo <= anchor) and np.all(anchor + side // 2 <= hi) and np.all(hi - lo >= side):
                return np.clip(start, lo, hi - side).tolist()
        return None
    if np.any(start > anchor) or np.any(start + side < anchor + side // 2):
        return None
    if np.any(((boxes[:, 0] < start + side) & (boxes[:, 1] > start)).all(1)):
        return None
    return start.tolist()


def make_index(index, cache_dir):
    if index["side"] != 192 or "surface_downsample" in index:
        raise ValueError("Expected the original 192³ Atlas index")
    transform = Affine.block_reduced(2).inverse()
    out = dict(side=192, jitter_vx=10, surface_downsample=2, scrolls=[], train_windows=[], val_windows=[])
    for i, sc in enumerate(index["scrolls"]):
        level = sc.get("volume_level", 0)
        with open_group(sc["volume"], cache_dir=cache_dir) as group:
            if not 9.35 <= (group.level(level).voxel_size or 0) <= 9.61:
                continue
            vol = group.level(level + 1)
            if not 18.7 <= vol.voxel_size <= 19.21:
                raise ValueError(f"Unexpected voxel size for {sc['scroll']}")
            a, b = np.asarray(group.placement(str(level)))
            c, d = np.asarray(group.placement(str(level + 1)))
            if not (np.allclose(c, 2*a) and np.allclose(d, b + a/2)):
                raise ValueError(f"Unsupported pyramid placement for {sc['scroll']}")
            shape, um = list(vol.shape), float(vol.voxel_size)
        boxes = np.asarray(sc["holdout_boxes"], dtype=np.int64).reshape(-1, 2, 3)
        boxes[:, 1] += 1  # round high bounds outwards
        boxes //= 2
        patches = []
        for p in sc["patches"]:
            patches.append(dict(p, bbox_min=transform.apply(p["bbox_min"]), bbox_max=transform.apply(p["bbox_max"]),
                                area=p["area"] / 4))
        scroll = dict(sc, patches=patches, volume_level=level + 1, voxel_um=um,
                      vol_shape_zyx=shape, z_cut=sc["z_cut"] // 2, holdout_boxes=boxes.tolist())
        j = len(out["scrolls"])
        out["scrolls"].append(scroll)
        for split in ("val_windows", "train_windows"):
            validation = split == "val_windows"
            bounds = np.array(shape[::-1])
            if not validation:
                bounds[2] = scroll["z_cut"]
            # A single source window supplies a consistent local numbering.
            # Additional patches train constancy, never mix independently signed IDs.
            chosen = {}
            for w in index[split]:
                if w["scroll_idx"] != i or set(w.get("val_groups", ())).intersection(index.get("side_val_groups", ())):
                    continue
                low = crop_origin(w["low_xyz"], bounds, boxes, validation)
                if low is None:
                    continue
                ids = w.get("wrap_ids") or {}
                if any(bool(patches[int(k)].get("held_out")) != validation for k in ids):
                    raise ValueError("Winding labels cross the train/validation split")
                candidate = dict(w, scroll_idx=j, low_xyz=low)
                if validation:
                    candidate["val_groups"] = [*w.get("val_groups", []), "um19" if um > 19 else "um18"]
                    candidate["ignored_patches"] = [k for k, p in enumerate(patches)
                        if (not p.get("held_out") or p["source"] != "atlas30k")
                        and all(a-8 <= high+1 and a+200 >= start
                                for a, start, high in zip(low, p["bbox_min"], p["bbox_max"]))]
                score = (len(set(ids.values())), len(ids), w["n_patches"])
                key = tuple(low)
                if key not in chosen or score > chosen[key][0]:
                    chosen[key] = score, candidate
            out[split].extend(w for _, w in chosen.values())
            print(sc["scroll"], um, split, len(chosen), flush=True)
    for split in ("train_windows", "val_windows"):
        out[split].sort(key=lambda w: len(set((w.get("wrap_ids") or {}).values())) < 2)
        if not any(len(set((w.get("wrap_ids") or {}).values())) >= 2 for w in out[split]):
            raise ValueError(f"No certified windows in {split}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache-dir", required=True)
    args = parser.parse_args()
    data = make_index(json.loads(args.index.read_text()), args.cache_dir)
    args.output.write_text(json.dumps(data))
    print("train", len(data["train_windows"]), "val", len(data["val_windows"]))
