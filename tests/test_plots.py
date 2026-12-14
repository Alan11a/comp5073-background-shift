"""只在 pytest 临时目录中生成模拟预测、统计表和图像。"""

import numpy as np
import pandas as pd

from scripts.plot_results import plot_results
from src.analysis import MODELS, SLOTS, SPLITS, paired_tables


def test_plot_results(tmp_path):
    tables = tmp_path / "tables"
    figures = tmp_path / "figures"
    tables.mkdir()
    rng = np.random.default_rng(5073)
    official = pd.DataFrame(rng.uniform(.1, 1, (8, 6)), index=MODELS, columns=SPLITS)
    official["bg_gap"] = official.mixed_same - official.mixed_rand
    official.to_csv(tables / "official.csv", index_label="model")

    rows = []
    for block in range(40):
        for fg in range(9):
            donors = [fg, fg] + [c for c in range(9) if c != fg]
            for slot, bg in zip(SLOTS, donors):
                rows.append(dict(sample_id=f"{block}/{fg}/{slot}", fg_id=f"{block}/{fg}",
                                 block=block, fg_class=fg, bg_class=bg, slot=slot,
                                 bg_id=f"{bg:02d}_class{bg}/{block}"))
    frame = pd.DataFrame(rows)
    for i, model in enumerate(MODELS):
        p = np.where(frame.slot.str.startswith("D"), .93 - i * .01, .95)
        frame[model] = np.where(rng.random(len(frame)) < p, frame.fg_class, -1)
    for name, table in paired_tables(frame).items():
        table.sample(frac=1, random_state=5).to_csv(tables / f"{name}.csv", index=False)

    plot_results(tmp_path)
    assert {p.stem for p in figures.iterdir()} == {
        "paired", "contrasts", "official", "transitions", "reversals"}
    source = tmp_path / "predictions"
    source.mkdir()
    for model in MODELS:
        predictions = frame.drop(columns=MODELS).assign(pred1k=1, pred9=frame[model])
        predictions.to_csv(source / f"{model}_paired.csv", index=False)
    plot_results(tmp_path)
    assert len(list(figures.iterdir())) == 12
    for name in ("paired", "contrasts", "official", "transitions", "reversals", "background_classes"):
        assert (figures / f"{name}.pdf").read_bytes().startswith(b"%PDF-")
        assert (figures / f"{name}.png").read_bytes().startswith(b"\x89PNG")
