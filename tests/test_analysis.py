"""合成预测仅用于检验统计公式和 CSV 对齐。"""

import numpy as np
import pandas as pd
import pytest

from src.analysis import (METRICS, MODELS, SLOTS, SPLITS, analyze, bootstrap,
                          foreground_scores, read_split)


def paired_frame():
    # 两个前景真值均为 0。D1 到 D8 的背景类别故意倒序。
    rows = []
    for block in (0, 1):
        for slot, bg in zip(SLOTS, [0, 0, *range(8, 0, -1)]):
            rows.append(dict(sample_id=f"{block}_{slot}", block=block, fg_id=f"0/{block}",
                             fg_class=0, bg_id=f"{bg}/{slot}", bg_class=bg, slot=slot))
    return pd.DataFrame(rows).assign(**dict.fromkeys(MODELS, 0))


def test_per_foreground_metrics():
    frame = paired_frame()
    frame["B1"] = [0, -1, 8, 8, -1, 0, 0, 0, 0, 0] + [-1] + [0] * 9
    _, scores = foreground_scores(frame.sample(frac=1, random_state=1))
    first, second = sorted(scores[:, 0], key=lambda row: -row[0])
    assert dict(zip(METRICS, first)) == {
        "S1": 1, "S2": 0, "D": 5/8, "H": 3/8, "R": 0, "T": 3/8, "gap": 3/8,
        "E": -5/8, "directed": 6/64, "H_same": 1, "hit": 1/8, "chance": 2/64,
    }
    assert second.tolist() == [0, 1, 1, 0, 1, 1, -1, 0, 0, 0, 0, 0]


def test_resampled_denominator_after_selection():
    # 区组 0、1、2 分别保留 2、1、0 个前景。空重采样不作为零准确率。
    blocks = np.array([0, 0, 1])
    scores = np.array([1, 1, 0])[:, None, None]
    draws = np.array([[1, 1, 1], [1, 2, 0], [2, 0, 1], [0, 0, 3]])
    assert bootstrap(blocks, scores, draws).ravel().tolist() == [2/3, 1/2, 1]


def test_tables_and_alignment(tmp_path):
    source = tmp_path / "predictions"
    source.mkdir()
    frame = paired_frame()
    for model, n_correct in zip(MODELS[:4], [7, 4, 0, 8]):
        frame.loc[frame.slot.isin(SLOTS[2 + n_correct:]), model] = -1
    frame.loc[frame.slot == "S2", "B2"] = -1
    frame.loc[frame.sample_id == "1_S1", "B4"] = -1
    frame.loc[(frame.block == 1) & frame.slot.str.startswith("D"), ["T1", "T3"]] = -1
    for seed, model in enumerate(MODELS):
        inputs = frame.drop(columns=MODELS).assign(pred1k=99, pred9=frame[model])
        inputs.sample(frac=1, random_state=seed).to_csv(source / f"{model}_paired.csv", index=False)
        for split in SPLITS:
            pred = [0, -1] if split == "mixed_rand" else [0, 0]
            inputs.head(2).assign(pred9=pred).to_csv(source / f"{model}_{split}.csv", index=False)

    analyze(tmp_path)
    tables = tmp_path / "tables"
    official = pd.read_csv(tables / "official.csv")
    assert official.model.tolist() == MODELS
    assert (official.bg_gap == 0.5).all()
    paired = pd.read_csv(tables / "paired.csv").query("subset == 'common' and metric == 'D'").set_index("model")
    assert paired.loc["B1", "n_fg"] == 1 and paired.loc["T1", "n_fg"] == 2
    assert paired.loc["T1", ["estimate", "ci_low", "ci_high"]].tolist() == [0.5, 0, 1]
    effects = pd.read_csv(tables / "contrasts.csv").query("subset == 'all' and metric == 'D'")
    base = effects.query("scale == 'Base'").set_index("contrast")
    assert base.loc["architecture", "estimate"] == -3/16
    assert base.loc["pretraining", "estimate"] == 5/16
    assert base.loc["interaction", "estimate"] == 11/8
    tiny = effects.query("scale == 'Tiny'").set_index("contrast")
    assert tiny.loc["arch_1k", ["estimate", "ci_low", "ci_high"]].tolist() == [0, 0, 0]
    ranks = pd.read_csv(tables / "reversals.csv")
    pair = ranks.query("subset == 'all' and model_a == 'B1' and model_b == 'B2'").set_index("metric")
    assert pair.loc["E", "reversal"] and not pair.loc["gap", "reversal"]
    assert pair.loc["E", "bootstrap_fraction"] == 1
    inputs.loc[0, "bg_id"] = "mismatch"
    inputs.to_csv(source / "T4_paired.csv", index=False)
    with pytest.raises(ValueError, match="样本清单"):
        read_split(source, "paired")


def test_reject_incomplete_or_invalid_pairing():
    frame = paired_frame()
    with pytest.raises(ValueError, match="D8"):
        foreground_scores(frame.iloc[:-1])
    frame.loc[2, "bg_class"] = 1
    with pytest.raises(ValueError, match="背景"):
        foreground_scores(frame)
