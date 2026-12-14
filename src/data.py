"""Build a fixed ImageNet-9 evaluation list from the official test release."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


SPLITS = ("original", "only_fg", "only_bg_t", "mixed_same", "mixed_rand", "mixed_next")


def class_dirs(root, split):
    dirs = sorted((root / split / "val").iterdir())
    if len(dirs) != 9 or any(not p.is_dir() for p in dirs):
        raise ValueError(f"{split}: expected nine class folders")
    return dirs


def official_list(root, split):
    rows = []
    for label, folder in enumerate(class_dirs(root, split)):
        images = sorted(folder.glob("*.JPEG"))
        if len(images) != 450:
            raise ValueError(f"{split}/{folder.name}: expected 450 images, found {len(images)}")
        for image in images:
            rows.append(dict(sample_id=f"{folder.name}/{image.name}", block=-1,
                             fg_id=f"{folder.name}/{image.stem}", fg_class=label,
                             bg_id="-", bg_class=-1, slot="-",
                             image=str(image.relative_to(root)), fg="-", bg="-", mask="-"))
    return pd.DataFrame(rows)


def paired_list(root, seed=5073):
    original = class_dirs(root, "original")
    backgrounds = class_dirs(root, "only_bg_t")
    masks = class_dirs(root, "fg_mask")
    if [p.name for p in original] != [p.name for p in backgrounds] or [p.name for p in original] != [p.name for p in masks]:
        raise ValueError("class directories differ")
    rng = np.random.default_rng(seed)
    foregrounds = []
    donors = []
    for label in range(9):
        fg = {p.stem: p for p in masks[label].glob("*.npy")}
        ori = {p.stem: p for p in original[label].glob("*.JPEG")}
        bg = {p.stem: p for p in backgrounds[label].glob("*.JPEG")}
        if len(fg) != 450 or len(bg) != 450 or set(fg) != set(ori):
            raise ValueError(f"{original[label].name}: expected 450 aligned foregrounds and backgrounds")
        shared = sorted(set(fg) & set(bg))
        fg_only = sorted(set(fg) - set(bg))
        bg_only = sorted(set(bg) - set(fg))
        rng.shuffle(shared)
        rng.shuffle(fg_only)
        rng.shuffle(bg_only)
        slots = list(zip(shared, shared)) + list(zip(fg_only, bg_only))
        rng.shuffle(slots)
        foregrounds.append([(ori[f], fg[f]) for f, _ in slots])
        donors.append([bg[b] for _, b in slots])

    rows = []
    for block in range(150):
        for j in range(3):
            for label in range(9):
                image, mask = foregrounds[label][3 * block + j]
                candidates = [("S1", label, (j + 1) % 3),
                              ("S2", label, (j + 2) % 3)]
                candidates += [(f"D{k + 1}", other, (j + 1) % 3)
                               for k, other in enumerate(c for c in range(9) if c != label)]
                for slot, other, donor_j in candidates:
                    bg = donors[other][3 * block + donor_j]
                    if other == label and bg.stem == image.stem:
                        raise ValueError("self background pairing")
                    rows.append(dict(sample_id=f"{original[label].name}/{image.stem}/{slot}",
                                     block=block, fg_id=f"{original[label].name}/{image.stem}",
                                     fg_class=label, bg_id=f"{backgrounds[other].name}/{bg.stem}",
                                     bg_class=other, slot=slot, image="-",
                                     fg=str(image.relative_to(root)), bg=str(bg.relative_to(root)),
                                     mask=str(mask.relative_to(root))))
    return pd.DataFrame(rows)


def build(root, output):
    root = Path(root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        official_list(root, split).to_csv(output / f"{split}.csv", index=False)
    paired_list(root).to_csv(output / "paired.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.data, args.output)
