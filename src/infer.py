"""Run the same ImageNet-9 images through each frozen 1000-class classifier."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
import timm


SPLITS = ("original", "only_fg", "only_bg_t", "mixed_same", "mixed_rand", "mixed_next", "paired")
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)


@lru_cache(maxsize=128)
def rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


@lru_cache(maxsize=128)
def mask_array(path):
    mask = np.load(path, allow_pickle=False)
    if mask.shape != (224, 224) or not np.isin(mask, (0, 1)).all():
        raise ValueError(f"bad foreground mask: {path}")
    return mask.astype(bool)


def pixels(row, root):
    if row["image"] != "-":
        result = rgb(str(root / row["image"]))
    else:
        foreground = rgb(str(root / row["fg"]))
        background = rgb(str(root / row["bg"]))
        mask = mask_array(str(root / row["mask"]))
        result = np.where(mask[:, :, None], foreground, background)
    if result.shape != (224, 224, 3):
        raise ValueError(f"bad image dimensions: {row['sample_id']}")
    return result


class ManifestDataset(Dataset):
    def __init__(self, frame, root):
        self.records = frame.to_dict("records")
        self.root = root

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        array = pixels(row, self.root)
        tensor = torch.from_numpy(np.array(array, copy=True)).permute(2, 0, 1).float() / 255
        return (tensor - MEAN) / STD


def model_from_file(name, path):
    if name == "baseline":
        from torchvision.models import resnet50

        model = resnet50(weights=None)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    else:
        import os

        os.environ["HF_HUB_OFFLINE"] = "1"
        # 通过 timm 的本地权重入口，保留 Swin 对旧版非持久缓冲区的兼容处理。
        local = {"file": str(path), "hf_hub_id": None, "url": None}
        model = timm.create_model(name, pretrained=True, pretrained_cfg_overlay=local)
    return model.eval()


def run(args):
    models = json.loads(Path("configs/models.json").read_text(encoding="utf-8"))
    mapping = json.loads(Path("configs/in_to_in9.json").read_text(encoding="utf-8"))
    lut = np.full(1000, -1, dtype=np.int8)
    for key, value in mapping.items():
        lut[int(key)] = value
    output = args.results / "predictions"
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    chosen_models = list(models) if args.model == "all" else [args.model]
    chosen_splits = SPLITS if args.split == "all" else [args.split]
    for key in chosen_models:
        if key == "baseline":
            name = "baseline"
            path = args.baseline
            if path is None:
                raise ValueError("--baseline is required")
        else:
            name = models[key]["name"]
            path = args.weights / f"{key}.safetensors"
        if not path.is_file():
            raise FileNotFoundError(path)
        model = model_from_file(name, path).to(args.device)
        for split in chosen_splits:
            target = output / f"{key}_{split}.csv"
            if target.exists() and not args.force:
                print(f"skip {target}", flush=True)
                continue
            frame = pd.read_csv(args.manifests / f"{split}.csv", keep_default_na=False)
            loader = DataLoader(ManifestDataset(frame, args.data), batch_size=args.batch_size,
                                shuffle=False, num_workers=args.workers, pin_memory=args.device == "cuda")
            preds = []
            with torch.inference_mode():
                for index, batch in enumerate(loader):
                    logits = model(batch.to(args.device, non_blocking=True))
                    preds.append(logits.argmax(dim=1).cpu().numpy())
                    if index % 100 == 0:
                        print(f"{key} {split}: {min((index + 1) * args.batch_size, len(frame))}/{len(frame)}", flush=True)
            frame["pred1k"] = np.concatenate(preds)
            frame["pred9"] = lut[frame.pred1k.to_numpy()]
            columns = ["sample_id", "block", "fg_id", "fg_class", "bg_id", "bg_class", "slot", "pred1k", "pred9"]
            temporary = target.with_suffix(".csv.part")
            frame[columns].to_csv(temporary, index=False)
            temporary.replace(target)
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--model", choices=("all", "baseline", "B1", "B2", "B3", "B4", "T1", "T2", "T3", "T4"), default="all")
    parser.add_argument("--split", choices=("all", *SPLITS), default="all")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    run(parser.parse_args())
