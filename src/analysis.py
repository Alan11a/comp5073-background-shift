"""ImageNet-9 官方点估计与固定前景的区组配对分析，数值均为比例。"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


MODELS = [f"{size}{i}" for size in "BT" for i in range(1, 5)]
SPLITS = ["original", "only_fg", "only_bg_t", "mixed_same", "mixed_rand", "mixed_next"]
SLOTS = ["S1", "S2", *[f"D{i}" for i in range(1, 9)]]
META = ["sample_id", "block", "fg_id", "fg_class", "bg_id", "bg_class", "slot"]
METRICS = ["S1", "S2", "D", "H", "R", "T", "gap", "E", "directed", "H_same", "hit", "chance"]
# 模型顺序为 ConvNeXt 1K、ConvNeXt 22K、Swin 1K、Swin 22K。
CONTRASTS = {
    "arch_1k": [-1, 0, 1, 0],
    "arch_22k": [0, -1, 0, 1],
    "pre_convnext": [-1, 1, 0, 0],
    "pre_swin": [0, 0, -1, 1],
    "architecture": [-0.5, -0.5, 0.5, 0.5],
    "pretraining": [-0.5, 0.5, -0.5, 0.5],
    "interaction": [1, -1, -1, 1],
}


def read_split(directory, split):
    """允许 CSV 的行顺序不同，拒绝缺行、重复样本和模型间清单漂移。"""
    predictions = {}
    for model in MODELS:
        path = directory / f"{model}_{split}.csv"
        frame = pd.read_csv(path, usecols=META + ["pred1k", "pred9"], keep_default_na=False,
                            dtype={"sample_id": str, "fg_id": str, "bg_id": str})
        frame = frame.set_index("sample_id").sort_index()
        if frame.empty or "" in frame.index or not frame.index.is_unique:
            raise ValueError(f"{path}: 空清单、缺少或重复 sample_id")
        for field, first, last in (("fg_class", 0, 8), ("pred1k", 0, 999), ("pred9", -1, 8)):
            if not frame[field].isin(range(first, last + 1)).all():
                raise ValueError(f"{path}: {field} 非法")
        predictions[model] = frame.pop("pred9")
        frame.pop("pred1k")
        if model == MODELS[0]:
            manifest = frame
        elif not manifest.equals(frame):
            raise ValueError(f"{path}: 样本清单与 {MODELS[0]} 不一致")
    return manifest.assign(**predictions)


def foreground_scores(frame):
    """把每个前景的十次预测归并为一组指标，D 内部按八个类别等权。"""
    rows = frame.set_index(["fg_id", "slot"])
    order = pd.MultiIndex.from_product([frame.fg_id.unique(), SLOTS])
    if len(rows) != len(order) or not order.isin(rows.index).all():
        raise ValueError("每个前景必须恰有 S1、S2 和 D1 到 D8")
    rows = rows.loc[order]
    fg = rows.fg_class.to_numpy().reshape(-1, 10)
    bg = rows.bg_class.to_numpy().reshape(-1, 10)
    block = rows.block.to_numpy().reshape(-1, 10)
    if (fg != fg[:, :1]).any() or (block != block[:, :1]).any():
        raise ValueError("同一前景的类别或区组不一致")
    classes = np.column_stack([fg[:, 0], bg[:, 2:]])
    if (bg[:, :2] != fg[:, :1]).any() or (np.sort(classes) != np.arange(9)).any():
        raise ValueError("同类背景或八个异类背景的类别不匹配")

    pred = rows[MODELS].to_numpy().reshape(-1, 10, len(MODELS))
    correct = pred == fg[:, :, None]
    s1, s2 = correct[:, 0], correct[:, 1]
    d = correct[:, 2:].mean(axis=1)
    harm = s1 * (1 - d)
    rescue = (~s1) * d
    same = s1 & ~s2
    hit = (pred[:, 2:] == bg[:, 2:, None]).mean(axis=1)
    chance = ((pred[:, 2:] >= 0) & ~correct[:, 2:]).mean(axis=1) / 8
    scores = np.stack([s1, s2, d, harm, rescue, harm + rescue, harm - rescue,
                       harm - same, hit - chance, same, hit, chance], axis=-1)
    return pd.factorize(block[:, 0], sort=True)[0], scores


def bootstrap(blocks, scores, draws):
    """首行为原样本，后续行复用同一套区组权重。子集按重采样后的前景数归一化。"""
    counts = np.bincount(blocks, minlength=draws.shape[1])
    totals = np.zeros((len(counts), scores.shape[1] * scores.shape[2]))
    np.add.at(totals, blocks, scores.reshape(len(scores), -1))
    n = draws @ counts
    sums = draws[n > 0] @ totals
    return (sums / n[n > 0, None]).reshape(-1, *scores.shape[1:])


def paired_tables(frame):
    blocks, scores = foreground_scores(frame)
    n_blocks = blocks.max() + 1
    rng = np.random.default_rng(5073)
    draws = rng.multinomial(n_blocks, np.full(n_blocks, 1 / n_blocks), size=10_000)
    draws = np.vstack([np.ones(n_blocks, dtype=int), draws])
    paired, contrasts, reversals = [], [], []
    for scale, start in (("Base", 0), ("Tiny", 4)):
        names = MODELS[start:start + 4]
        group = scores[:, start:start + 4]
        common = group[:, :, METRICS.index("S1")].all(axis=1)
        if not common.any():
            raise ValueError(f"{scale}: 四个模型没有共同 S1 正确的前景")
        for subset, mask in (("all", np.ones(len(group), dtype=bool)), ("common", common)):
            info = dict(scale=scale, subset=subset, n_fg=mask.sum())
            values = bootstrap(blocks[mask], group[mask], draws)
            effects = np.array(list(CONTRASTS.values())) @ values
            for table, key, labels, data in ((paired, "model", names, values),
                                             (contrasts, "contrast", CONTRASTS, effects)):
                lo, hi = np.percentile(data[1:], [2.5, 97.5], axis=0)
                for i, label in enumerate(labels):
                    for j, metric in enumerate(METRICS):
                        table.append({**info, key: label, "metric": metric,
                                      "estimate": data[0, i, j], "ci_low": lo[i, j], "ci_high": hi[i, j]})
            for a, b in combinations(range(4), 2):
                diff = values[:, a] - values[:, b]
                d = diff[:, METRICS.index("D")]
                d_lo, d_hi = np.percentile(d[1:], [2.5, 97.5])
                for metric in ("E", "gap"):
                    delta = diff[:, METRICS.index(metric)]
                    lo, hi = np.percentile(delta[1:], [2.5, 97.5])
                    # D 越大越好，E 和 gap 越小越好。差值严格同号才反转。
                    reversed_rank = d * delta > 0
                    reversals.append(dict(**info, model_a=names[a], model_b=names[b], metric=metric,
                                          d_diff=d[0], d_ci_low=d_lo, d_ci_high=d_hi,
                                          metric_diff=delta[0], metric_ci_low=lo, metric_ci_high=hi,
                                          reversal=reversed_rank[0], bootstrap_fraction=reversed_rank[1:].mean()))
    return {"paired": pd.DataFrame(paired), "contrasts": pd.DataFrame(contrasts),
            "reversals": pd.DataFrame(reversals)}


def analyze(results):
    source = results / "predictions"
    official = pd.DataFrame(index=pd.Index(MODELS, name="model"))
    for split in SPLITS:
        frame = read_split(source, split)
        official[split] = frame[MODELS].eq(frame.fg_class, axis=0).mean()
    official["bg_gap"] = official.mixed_same - official.mixed_rand
    tables = paired_tables(read_split(source, "paired"))
    tables["official"] = official.reset_index()
    target = results / "tables"
    target.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(target / f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    analyze(parser.parse_args().results)
