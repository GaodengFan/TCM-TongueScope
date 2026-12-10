# TCM-TongueScope

用 **Qwen2-VL-2B-Instruct** 做舌象图像微调。支持 TonguExpert 的舌质颜色、舌苔颜色、裂纹程度和齿痕程度识别，以及 Mendeley T2DM 数据集的糖尿病诊断分组预测。两项任务分别提供数据清单、训练和评估命令。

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

# 正式训练，默认 10 轮、单步批量 1、梯度累计 8 次。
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

## 糖尿病诊断分类

新增 Mendeley **Type 2 Diabetes Mellitus Tongue Dataset v2**，标签为「2型糖尿病」和「非糖尿病」。发布方说明用病历及血液检查确认分组。采用 CC BY 4.0，使用时请引用 Muhammad Saddam Zikri Dalimunthe、Rossy Nurhasanah 的数据集，DOI 为 `10.17632/hyb44jf936.2`。[数据与许可](https://data.mendeley.com/datasets/hyb44jf936/2)

下载并保留原始压缩包，按官方划分提取每张源照片的一份图像。训练和验证集保留 `resized` 图像，旋转、翻转副本跳过。共 350 张训练图、100 张验证图和 50 张测试图，各划分两类均衡。处理过程校验源照片编号和解码像素重复，生成标签清单及来源记录。发布方报告每人拍摄五张照片，压缩包没有提供受试者 ID 对应表，当前结果的受试者独立性尚未验证。当前清单保存本机图像绝对路径，迁移项目后重新运行预处理命令。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m tonguescope.prepare_t2dm

# 原模型诊断基线，保存每张图的参考标签与预测。
& $py -m tonguescope.predict --base-model --no-4bit --manifest data/t2dm/prepared/test.jsonl --metrics outputs/t2dm-baseline/metrics.json --predictions outputs/t2dm-baseline/predictions.jsonl

# 用诊断标签进行 10 轮 QLoRA 微调。
& $py -m tonguescope.train --epochs 10 --manifest-dir data/t2dm/prepared --output-dir outputs/qwen2-vl-t2dm-10epochs

# 评估诊断准确率、敏感度、特异度、平衡准确率及混淆矩阵。
& $py -m tonguescope.predict --no-4bit --adapter-dir outputs/qwen2-vl-t2dm-10epochs/adapter --manifest data/t2dm/prepared/test.jsonl --metrics outputs/qwen2-vl-t2dm-10epochs/test_metrics.json --predictions outputs/qwen2-vl-t2dm-10epochs/test_predictions.jsonl

# 对一张图片输出糖尿病诊断分组。
& $py -m tonguescope.predict --no-4bit --adapter-dir outputs/qwen2-vl-t2dm-10epochs/adapter --image path/to/tongue.jpg --diagnosis
```

单图输出示例为 `{"糖尿病诊断": "2型糖尿病"}`。这是该数据集定义的二分类任务，适用范围限于实验性糖尿病分组预测。模型在不同疾病和中医证候上的诊断能力仍需各自的临床标签支持。训练采用验证集损失选择适配器，测试集用于最终报告。

三组评估使用同一份 50 张图像的测试集，均以 BF16 加载基座，图像词元上限为 256。

| 指标 | 原模型 | 3 轮配置 | 10 轮配置 |
| --- | ---: | ---: | ---: |
| 准确率 | 54%（27/50） | 66%（33/50） | 74%（37/50） |
| 敏感度 | 56% | 64% | 88% |
| 特异度 | 52% | 68% | 60% |

10 轮配置完成 430 个优化步骤，训练器记录为 9.78 轮。最终评估使用验证集损失最低的检查点 `checkpoint-132`，来自本次训练的第 3 轮。三组结果见本机的 `outputs/qwen2-vl-t2dm-10epochs/comparison.json`。结果基于小规模官方测试划分，受试者独立性尚未验证。

## 舌象特征数据来源

- 基座模型采用 Apache 2.0 许可。下载源为 Qwen 的 ModelScope 仓库。[模型卡](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) · [ModelScope](https://modelscope.cn/models/Qwen/Qwen2-VL-2B-Instruct)
- TonguExpert 数据由发布方提供公开下载。使用数据时请引用 Li 等人的 TonguExpert 论文。[数据发布页](https://www.biosino.org/TonguExpert/index) · [原论文](https://doi.org/10.1007/s43657-024-00210-9)
