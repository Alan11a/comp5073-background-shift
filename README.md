# COMP5073 · Background Shift

**在异类背景上更准的模型，也更少因为换背景而把物体认错吗？** 本项目在 ImageNet-9 上固定物体前景，比较 ConvNeXt 和 Swin 的八份公开分类权重。所有评测只做推理。每个前景使用两个同类背景、其余八类各一个背景，分别统计由对转错和由错转对。

| 规模 | ConvNeXt · 1K | ConvNeXt · 22K→1K | Swin · 1K | Swin · 22K→1K |
|---|---|---|---|---|
| Base 主实验 | B1 | B2 | B3 | B4 |
| Tiny 复核 | T1 | T2 | T3 | T4 |

1K 表示仅在 ImageNet-1K 上训练。22K→1K 表示先在 ImageNet-22K 上预训练，再在 1K 上微调。每格对应一个公开权重，差异同时可能来自模型结构、数据、优化和微调策略。

[研究计划](PLAN.md) · [实验设计与指标](docs/experiment_design.md) · [文献对比](docs/related_work.md) · [实测结果与判读](docs/results.md) · [参考文献](docs/references.bib)

组员开始写报告前可先阅读[组员交接说明](docs/team_handoff.md)。逐图预测已随仓库提交，位于 [results/predictions](results/predictions/)。

## 1. 准备环境

以下命令在仓库根目录的 Windows PowerShell 中依次执行，需要 Conda 和 `curl.exe`。缓存目录放在仓库外。示例使用 D 盘，可替换为自己的目录。后续代码块沿用同一窗口的变量。

```powershell
$cache = 'D:\Codex_tmp\in9-cache'
$data = Join-Path $cache 'data\bg_challenge'
$weights = Join-Path $cache 'weights'
$manifests = Join-Path $cache 'manifests'
$baseline = Join-Path $weights 'baseline.pth'
$results = 'results'
$device = 'cuda'
New-Item -ItemType Directory -Force -Path $cache | Out-Null
$env:TMP = $cache
$env:TEMP = $cache
```

### 推荐方案 · 独立 Conda 环境

下面的组合对应 Windows x64、Python 3.8.20、PyTorch 2.0.0、torchvision 0.15.0 和 CUDA 11.8。PyTorch 与 torchvision 使用[官方对应的 Conda 版本](https://pytorch.org/get-started/previous-versions/#v200)。[清华 Conda 镜像](https://mirrors.tuna.tsinghua.edu.cn/help/anaconda/)提供 PyTorch 和主仓库。因国内镜像缺少部分 NVIDIA 运行时包，NVIDIA 通道使用官方源。其余 Python 依赖走[清华 PyPI 镜像](https://mirrors.tuna.tsinghua.edu.cn/help/pypi/)。这些命令只为本次安装选择源。

```powershell
conda create -n comp5073-infer --override-channels `
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/pytorch `
  -c https://conda.anaconda.org/nvidia `
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main `
  python=3.8.20 pip pytorch=2.0.0 torchvision=0.15.0 pytorch-cuda=11.8 numpy=1.24.3
conda activate comp5073-infer
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
python -m pip check
python -m pytest -q
```

只有 CPU 时，把创建命令中的 `pytorch-cuda=11.8` 换成 `cpuonly`，省去 NVIDIA 通道，并设置 `$device = 'cpu'`。显存不足时可把后文推理命令的 `--batch-size 8` 调小。

### 备选方案 · 已有 CV-learn 环境和临时 lib

仅在已有兼容的 `CV-learn` 环境时使用。基础环境须已提供上述 PyTorch 组合以及 NumPy、Pandas、Pillow、Matplotlib、PyYAML 等依赖。若已经有配套的临时库，将 `$lib` 指向该目录并跳过安装行。否则用空目录，只把缺少的五个推理包安装到其中。此处使用 `--no-deps` 是为了复用已有的 PyTorch 和科学计算库，须检查依赖及导入是否通过。测试工具由推荐环境提供。

```powershell
conda activate CV-learn
$lib = Join-Path $cache 'lib'
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --target $lib --no-deps timm==1.0.22 safetensors==0.5.3 huggingface-hub==0.30.2 fsspec==2025.3.0 tqdm==4.67.1
$env:PYTHONPATH = (@($lib, $env:PYTHONPATH) | Where-Object { $_ }) -join [IO.Path]::PathSeparator
python -m pip check
```

两种环境任选其一。运行下列检查，使用 GPU 时最后一项应为 `True`。临时库只在当前窗口生效，切换到独立环境时请用新窗口重新设置路径变量。

```powershell
python -c "import torch, torchvision, timm, numpy, pandas, PIL, matplotlib, safetensors; print(torch.__version__, torchvision.__version__, timm.__version__, torch.cuda.is_available())"
```

## 2. 获取测试数据和模型权重

```powershell
python scripts/fetch_data.py --cache $cache
python scripts/fetch_weights.py --cache $cache
python src/data.py --data $data --output $manifests
```

- [官方测试包](https://github.com/MadryLab/backgrounds_challenge/releases/tag/data)以 `in9.tar.gz` 缓存。下载脚本核对长度与 SHA-256，再解压到 `$cache\data\bg_challenge`。若已有官方压缩包，可将它以该文件名放入缓存，再运行脚本校验和解压。
- 八份模型权重共约 1.87 GB，存放于 `$weights`。脚本优先使用 ModelScope，下载失败或校验不符时回退至 Hugging Face 固定版本。脚本按[模型清单](configs/models.json)核对字节数和 SHA-256。中断后重复运行即可续传，已校验的文件会跳过。
- 清单包含六种官方条件和一份自建配对。标准规模为每种官方条件 4,050 行、配对清单 40,500 行，均不计表头。配对图在推理时按掩码合成。

## 3. 先核对 ResNet-50 基线

使用 [MadryLab 指定的官方 PyTorch 权重](https://github.com/MadryLab/backgrounds_challenge#backgrounds-challenge-leaderboard)。基线单独下载，文件名含 SHA-256 前缀 `19c8e357`。下面核对完整散列后才运行。

```powershell
if (-not (Test-Path -LiteralPath $baseline)) {
    curl.exe --proto '=https' -fSL --retry 3 -o "$baseline.part" https://download.pytorch.org/models/resnet50-19c8e357.pth
    if ($LASTEXITCODE -ne 0) { throw 'ResNet-50 download failed' }
    Move-Item -LiteralPath "$baseline.part" -Destination $baseline
}
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $baseline).Hash -ne '19c8e3572231adff6824a2da93fd67b5986919a2e65f8b6007eab4edee220097') {
    throw 'ResNet-50 SHA-256 mismatch'
}
foreach ($split in 'original', 'mixed_same', 'mixed_rand') {
    python src/infer.py --model baseline --baseline $baseline --split $split --data $data --manifests $manifests --weights $weights --results $results --device $device --batch-size 8
    if ($LASTEXITCODE -ne 0) { throw "Inference failed for $split" }
    $rows = Import-Csv -LiteralPath (Join-Path $results "predictions\baseline_$split.csv")
    $correct = @($rows | Where-Object { $_.pred9 -eq $_.fg_class }).Count
    '{0}  {1:F2}%' -f $split, (100 * $correct / $rows.Count)
}
```

[官方参考准确率](https://github.com/MadryLab/backgrounds_challenge#test-accuracy-results-on-imagenet-9)依次为 95.6%、86.2%、78.9%。任一偏差超过 0.5 个百分点时先检查权重、测试包和[类别映射](configs/in_to_in9.json)。预测先在 1,000 类取 Top-1，再映射到九类，映射外按错。

## 4. 运行八个模型并汇总

```powershell
python src/infer.py --model all --split all --data $data --manifests $manifests --weights $weights --results $results --device $device --batch-size 8
python src/analysis.py --results $results
python scripts/plot_results.py --results $results
```

可先将 `--model all --split all` 改为 `--model B1 --split original` 试跑。推理按模型和条件保存 CSV，重复运行会跳过已有结果。更换数据、清单或权重后，请改用新的 `$results` 目录，或明确指定 `--force` 重新计算。统计程序需要八个模型各七份预测，三份基线预测无需参与。

## 5. 阅读结果

默认输出在 `results/`。表格中的比例和差值均以 1 为单位。准确率乘 100 转成百分数，准确率差乘 100 转成百分点。

| 文件 | 建议先看什么 |
|---|---|
| `tables/official.csv` | 六种官方条件的准确率。`bg_gap` 为 Mixed-Same 减 Mixed-Rand |
| `tables/paired.csv` | `subset=all` 为主分析。`D` 是八类异类背景准确率，越高越好。`E` 扣除同类换图也会造成的对转错，越低表示额外错误越少 |
| `tables/contrasts.csv` | 架构差按 Swin 减 ConvNeXt，训练路径差按 22K→1K 减仅 1K。结合区组重采样的 95% 区间看差值 |
| `tables/reversals.csv` | 同一规模内的成对比较。`reversal=True` 表示较准的模型反而有较大的 E 或净降幅，具体看 `metric` |
| `figures/` | 英文 PNG 和 PDF。四张汇总表可重绘主要图，按背景来源类拆分的热力图另需八份配对预测 |

官方 Mixed-Rand 允许抽到同类背景，自建 D 对其余八类等权。两者分开解读。配对表中 H、R 分别是对转错和错转对的联合比例，净降幅为 H−R，正确性变化率为 H+R。`subset=common` 限定同一规模的四个模型在首个同类背景上均正确，用于检查起点差异。

仓库保留代码、配置、逐图预测和汇总结果。原始图片、合成图、模型权重、案例图和运行环境保存在本地。请遵守[数据发布方的使用说明](https://github.com/MadryLab/backgrounds_challenge)。
