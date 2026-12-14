"""下载并核对 timm 权重，优先使用 ModelScope。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess


def verified(path, meta):
    if not path.is_file() or path.stat().st_size != meta["size"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest() == meta["sha256"]


def fetch(directory, key, meta):
    path = directory / f"{key}.safetensors"
    if verified(path, meta):
        print(f"{key} cached, SHA-256 OK", flush=True)
        return

    tmp = path.with_suffix(".safetensors.part")
    if verified(tmp, meta):
        tmp.replace(path)
        print(f"{key} recovered, SHA-256 OK", flush=True)
        return
    if tmp.exists() and tmp.stat().st_size >= meta["size"]:
        tmp.unlink()

    name = meta["name"]
    for url in (
        f"https://modelscope.cn/models/timm/{name}/resolve/master/model.safetensors",
        f"https://huggingface.co/timm/{name}/resolve/{meta['revision']}/model.safetensors?download=true",
    ):
        print(f"{key} {url}", flush=True)
        # 若服务器不支持续传，或续传后哈希不符，去掉旧片段重试一次。
        for _ in range(2):
            resume = tmp.exists() and tmp.stat().st_size > 0
            result = subprocess.run([
                "curl", "--proto", "=https", "-fsSL", "--connect-timeout", "15",
                "--speed-limit", "1024", "--speed-time", "30", "--retry", "2",
                "-C", "-", "-o", str(tmp), url,
            ])
            if verified(tmp, meta):
                tmp.replace(path)
                print(f"{key} SHA-256 OK", flush=True)
                return
            if result.returncode not in (0, 33, 36):
                break  # 网络中断时保留已下载的部分，供下一个源或下次运行续传。
            tmp.unlink(missing_ok=True)
            if not resume:
                break
        print(f"{key} download or checksum failed", flush=True)
    raise RuntimeError(f"{key}: no verified weights")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    directory = parser.parse_args().cache / "weights"
    directory.mkdir(parents=True, exist_ok=True)
    models = json.loads(Path("configs/models.json").read_text(encoding="utf-8"))
    with ThreadPoolExecutor(2) as pool:
        tasks = [pool.submit(fetch, directory, key, meta) for key, meta in models.items()]
        for task in tasks:
            task.result()
