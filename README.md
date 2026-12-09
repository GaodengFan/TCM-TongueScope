# TCM-TongueScope

用 **Qwen2-VL-2B-Instruct** 和 **TonguExpert** 人工标注做舌象图像微调。输入一张舌部照片，输出舌质颜色、舌苔颜色、裂纹程度和齿痕程度四项研究用预测。训练标签覆盖这四类可见特征，临床诊断和处方需要独立的临床评估。

## 环境和下载

使用 Python 3.11、NVIDIA GPU 和 CUDA 版 PyTorch。以下命令在仓库根目录执行，示例使用 Windows PowerShell 和 CUDA 12.4 构建。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
& $py -m pip install -r requirements.txt
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available())"

& $py -m tonguescope.download all
& $py -m tonguescope.prepare
```

下载命令也接受 `model` 或 `data`。所有文件保存在仓库内，下载完成时校验 SHA-256。模型分片约 4.42 GB，数据压缩包约 317 MB。

| 相对仓库根目录的路径 | 内容 |
| --- | --- |
| `models/Qwen2-VL-2B-Instruct/` | 本地基座模型、分词器和图像处理配置 |
| `data/tonguexpert/raw/TonguExpertDatabase.zip` | 发布方的原始数据包 |
| `data/tonguexpert/images/` | 有可用人工标注的原图 |
| `data/tonguexpert/prepared/` | 训练、验证、测试 JSONL 和样本统计 `summary.json` |
| `outputs/qwen2-vl-tonguexpert/` | 训练检查点、指标和 `adapter/` |

TonguExpert 压缩包有 5,992 张原图，当前版本中有 1,586 张至少有一项人工标注，共 1,945 个图像问答。按图像先划分再展开问答，默认种子为 `42`，划分为 1,270 张训练图、158 张验证图和 158 张测试图。相同字节内容的图像归入同一划分。`NA` 字段跳过，且训练只使用人工标注表。裂纹和齿痕的标签包含轻度和重度，数据没有人工标注的「无」类别。

## 微调

默认单卡训练，冻结视觉编码器，对语言模型的注意力和前馈投影层应用 4-bit NF4 QLoRA。训练损失只计算助手回答，图像、提示及填充词元均从损失中屏蔽。每轮计算验证集损失，保存最佳验证损失对应的适配器及图像处理器。

```powershell
# 先用少量真实样本验证 CUDA、模型加载和保存流程。
& $py -m tonguescope.train --output-dir outputs/smoke --max-steps 2 --max-train-samples 4 --max-val-samples 2 --gradient-accumulation-steps 2

# 正式训练，默认 3 轮、单步批量 1、梯度累计 8 次。
& $py -m tonguescope.train

# 用相同的训练参数从最近保存的检查点恢复。
& $py -m tonguescope.train --resume
```

显存紧张时，可用 `--max-image-tokens 128` 减少图像词元。显存充足时可用 `--no-4bit` 训练未量化基座上的 LoRA。训练用 `--output-dir` 改过路径时，推理用 `--adapter-dir` 指向相应的 `adapter/` 目录。

## 推理和测试集评估

```powershell
# 用测试集的第一张舌图试跑单图推理。
$row = Get-Content data/tonguexpert/prepared/test.jsonl -Encoding UTF8 -TotalCount 1 | ConvertFrom-Json
$image = Join-Path data/tonguexpert $row.image
& $py -m tonguescope.predict --image $image
# 如果只运行了上面的小样本验证，请指定它的适配器。
& $py -m tonguescope.predict --image $image --adapter-dir outputs/smoke/adapter

# 对测试集的已标注字段生成预测并计算分类准确率。
& $py -m tonguescope.predict --manifest data/tonguexpert/prepared/test.jsonl
```

单图推理输出四项中文 JSON 字段。某个输出不属于该字段的标注类别时，返回 `null`。评估按字段报告标注样本数、无效输出数和准确率，另报告每张图的已标注字段全部预测正确的比例。

## 来源

- 基座模型采用 Apache 2.0 许可。下载源为 Qwen 的 ModelScope 仓库。[模型卡](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) · [ModelScope](https://modelscope.cn/models/Qwen/Qwen2-VL-2B-Instruct)
- TonguExpert 数据由发布方提供公开下载。使用数据时请引用 Li 等人的 TonguExpert 论文。[数据发布页](https://www.biosino.org/TonguExpert/index) · [原论文](https://doi.org/10.1007/s43657-024-00210-9)
