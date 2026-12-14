# ZTFD 论文复现进度

## 核查范围与当前状态

2026-12-14 核查 fork 的 `main`（`a687665f24aa18f28e6749fc88bfe10f0ecadad7`）、[作者上游 Brutcher/ZTFD](https://github.com/Brutcher/ZTFD) 的 `main`（`146f5ab85399949d3db951191045a6c76289559b`），以及 [TechnicalSupplement2027.pdf](https://github.com/ZinniaFA/ZTFD/blob/a687665f24aa18f28e6749fc88bfe10f0ecadad7/TechnicalSupplement2027.pdf) 全四页。补充材料使用 Z-Prototype 名称。核查覆盖 COCO 数据、视觉和文本原型、DINO 训练与适配、损失、评估、批量启动脚本及相应测试。CDFSOD 与可视化入口单独列出。两个公开仓库的可见源码树均缺根目录 `datasets/`，可见分支、标签和 Release 未找到含这些模块的独立补充包。另需主论文结果表或作者发布的运行清单，才能核定全部结果行与消融范围。

| 状态 | 证据 |
| --- | --- |
| 服务器环境与 CUDA 算子已验证（接管记录） | Conda 依赖和实际 GPU 计算已验证，MSDeformAttn 已编译且 9 项算子测试通过，DINOv2 ViT-B/14 GPU 推理通过。此轮未在服务器重跑。 |
| 兼容性修复已同步（Git 核实） | 提交 `a687665` 将 `DINO-main/models/dino/ops/src/cuda/ms_deform_attn_cuda.cu` 的 dispatch 改用 `value.scalar_type()`，并在 `DINO-main/models/dino/ops/test.py` 加入 `fast_mode=True`、`nondet_tol=1e-8`。同提交加入 `.gitignore`。 |
| COCO ZIP 已有（接管记录） | train2017、val2017、annotations_trainval2017。CRC、解压完整性、划分文件均待验。 |
| 正式训练与评估待开始 | 当前源码的 `python scripts/prepare_coco_fsod_splits.py --help` 已实测在导入阶段报 `ModuleNotFoundError: No module named 'datasets'`。尚无复现指标。 |

## 补充材料协议与仓库执行链

1. **COCO 2017 数据和划分。** 从 `train2017` 清理有效 bbox 和类别，使用 60 个 base 类训练。补充材料 A 列出 novel 类为 airplane、bicycle、bird、boat、bottle、bus、car、cat、chair、cow、dining table、dog、horse、motorcycle、person、potted plant、sheep、couch、train、tv。以 COCO 原始类别 ID 匹配。按 shot 和 seed 在 novel 训练标注中不放回抽样，每类精确 K 个**框**。在 `val2017` novel 类上评估。对应入口 `scripts/prepare_coco_fsod_splits.py`，产物 `base_train.json`、`base_val.json`、`novel_val.json` 和 `novel_{K}_shot_seed{s}.json`。脚本默认 K 为 1、2、3、5、10、30，seed 为 0–9，最小面积 1 且默认排除 crowd。PDF 未给出正式运行所用全部 shot/seed、类别排列 seed 或抽样前排序细节。固定上述已公布的 novel 类表，具体实例名单以原始 split JSON 或抽样实现为准。`prepare_coco_fewshot.py` 是另一条准备路径，文件名和划分协议需验证后才能复用。
2. **训练 base DINO。** `scripts/train_dino_fsod_base.py` 创建 base-only COCO 视图，链接现有图像目录，把 base JSON 映射为标准 COCO 文件名，再调用 `DINO-main/main.py` 与 `DINO-main/config/DINO/DINO_4scale.py`。模型用 6 层 encoder、6 层 decoder、4 feature levels、hidden 256、8 heads、900 queries。产物默认在 `outputs/checkpoints_dino_official_base/checkpoint.pth`。包装器默认 10 epochs、batch 2、lr drop 9、seed 42。补充材料表 2 给出 30 epochs、batch 1、固定 LR 和 300 iterations/epoch，但未清楚说明 base DINO 是否使用独立日程。需作者确认 base 启动配置、初始化及最终选用 checkpoint。`train_dino_fsod_base_prototype.py` 是另一个带 base 原型的训练入口，需有作者运行证据才纳入主结果。
3. **构建每组 K/s 的原型。** `scripts/build_coco_novel_prototypes.py` 调用 `build_visual_prototypes.py` 和 `build_text_prototypes.py`。DINOv2 ViT-B/14 以 518 提取支撑图像特征及 attention，按框 RoIAlign，通过 0.30/0.70 分位划分背景、边界和前景，Z-Entropy 频道加权后聚合类别原型，另用 Sinkhorn 形成视觉角色子原型。文本用类别固定六视图，经 CLIP ViT-B/16 编码、全局去中心并去掉 1 个 PCA 分量。输出 `outputs/{visual,text}_prototypes/MS-COCO_novel_{K}shot_seed{s}_{visual,text}_prototypes.pt`，核对类别 ID 及排序。包装器覆盖同一 `annotations/{K}_shot.json` 临时文件，和默认文本描述缓存路径均不按 seed 区分。当前流程应串行，审计时优先分别调用两个子入口并显式使用种子 split（视觉 `--split`、文本 `--split`）。
4. **Novel 适配。** `scripts/finetune_dino_fsod_novel.py` 使用外部 DINO backend、对应 K/s 的原型与 `novel_{K}_shot_seed{s}`，从 base detector 权重出发，通过文本引导融合角色子原型，指导 top-k 查询排序和 content query 初始化，以查询与原型的余弦相似度分类，可用有界特征残差。表 2 的训练设置是 AdamW、LR `1e-5` 固定、weight decay `1e-4`、30 epochs、300 iterations/epoch、batch 1。匈牙利匹配及检测损失的分类/L1/GIoU 系数 2/5/2，aux/DN/objectness 1，PGCL 0.1、温度 0.2。产物 `dino_fsod_novel_{K}shot_seed{s}_epoch{epoch}.pt`。Base DINO 和 ZTFD wrapper 快照的参数键空间须分别核查，前者优先检查 `--dino-checkpoint` 的实际加载覆盖范围，后者才按 `--base-checkpoint` 的 wrapper state dict 语义核对。对 `strict=False` 的 missing/unexpected keys 做审计。
5. **Novel val 推理和汇总。** `scripts/evaluate_dino_fsod_coco.py` 使用相同的权重、模型开关和 K/s 原型，读取 `novel_val.json`。将 logits 转成前景分数，以 0.001 筛选，逐类 NMS IoU 0.5，每图保留 100 个预测，将内部类别索引映射回 COCO ID。完整评估不传 `--max-images`。COCOeval 的 bbox 指标为 mAP（IoU 0.50:0.05:0.95）、AP50、AP75、AP_small、AP_medium、AP_large。保存预测 JSON、summary JSON 和日志，再按论文实际 seed 汇总。原始 AP 为 0–1，表格若按 0–100 展示应注明换算。
6. **扩展实验。** `run_dino_fsod_seed_sweep.py` 与 `run_ztfd_ablation.py` 可用于查看批量参数与候选实验组合，确认每个配置和论文结果行的对应关系后再执行。CDFSOD 另有 `train_cdfsod.py`、`evaluate_cdfsod_nap.py`，默认域为 ArTaxOr、clipart1k、DIOR、FISH、NEU-DET、UODD，shot 为 1/5/10。补充材料 A–C 明确的主协议只覆盖 COCO，当前无需下载 CDFSOD。热图、可视化及文档脚本待主论文核定范围。

## 确认的缺失模块

| 文件 | 已有契约与影响 |
| --- | --- |
| `datasets/coco_fsod.py` | 提供 `coco_voc_novel_category_ids(categories)`、`prepare_coco_fsod_splits(coco_root, shots, seeds, min_area, keep_crowd)`。划分命令和 base 入口导入它。`tests/test_coco_fsod_splits.py` 检查类别映射、base/novel JSON 和 1-shot 共 20 框。 |
| `datasets/cdfsod_query.py` | 提供 `CDFSODQueryDataset(root, split, image_size, class_ids)` 和 `MixedDomainEpisodeSampler`。`engine/train_one_epoch.py` 从 `sample()` 接收 domain、images、targets。COCO novel/base prototype 和 CDFSOD 训练共用。现有 FISH 测试检查 float32 图像、归一化框和 long 标签，无 FISH 数据时会直接返回。需结合损失核查归一化 cxcywh 和连续类别索引，以及几何增强对框的同步变换。 |
| `datasets/cdfsod_support.py` | 提供 `CDFSODSupportSet(root, split)` 和 `iter_crops(padding=...)`，实例含 dataset、image_id、annotation_id、category_id、category_name、file_name。用于 Qwen 或裁剪文本路径。固定类别描述分支运行时不需要 crop，但 `build_text_prototypes.py` 顶层仍导入它，故 COCO 正式路径也被 import 阻塞。视觉原型入口自有标注及图像加载逻辑。 |
| `datasets/fish_support.py` | 提供 `load_fish_support_batch(fish_root, shot, image_size)`。FISH 演示与测试期待 images、xyxy boxes、labels、metas。与 COCO 主流程无直接依赖。 |

`DINO-main/datasets/` 是随 DINO 提供的独立包。保留其路径及导入方式，核查新增根包与 DINO 子进程的同名包解析。若获取不到作者实现，优先交付 COCO 划分和训练加载契约，并处理类别文本入口对可选 crop 分支的导入依赖。按证据记录自行重建的抽样、增强和采样器。FISH 实现随正式范围确认后再安排。

## 配置差异与待核实事项

| 项目 | 补充材料与现有代码的差异 |
| --- | --- |
| Base 初始化 | 表 3/4 要求 base-trained DINO。`run_dino_fsod_seed_sweep.py` 默认 `zhang_like_no_base`，使用通用 DINO 路径且默认输出为 `zhang`。消融脚本也默认通用 DINO 权重。两者均无 base 训练阶段，`--final-ztfd-preset` 也不会补做该阶段。确认初始通用权重的训练类别，若含 novel 类，在记录中明确其预训练暴露。 |
| Z-Entropy / 子原型 | 表 2 是 masked-Z alpha 0.10、η 0.50、β 0.30、τstab 1.0，空间/语义/实例/冗余系数 0.60/0.35/0.05/0.00，15 个子原型。视觉默认是 10 个、η 2.0、0.45/0.25/0.30 和冗余强度 0.25。`--final-ztfd-preset` 覆盖主要 masked-Z 参数，仍需显式对齐数量。`run_ztfd_ablation.py` 含 `subproto_15`。还需核对 β 在原始实现中的映射，以及 10 轮、momentum 0.5、Sinkhorn 温度 0.1/3 次和融合/查询温度 0.2。 |
| 文本内容 | 表 1 是固定六视图。`--source category` 符合分支选择，但 `build_category_descriptions` 增加了词语、可选域提示和上位类别，字符串与表 1 不完全相同。需要原始 prompt 清单或缓存确认，保留实际输入。 |
| 原型与增强 | PDF 叙述按 episode 重建支撑分支，并列出 DINO 式翻转、多尺度、可选裁剪和 ImageNet 归一化。现有微调读取预计算原型，前向继续执行可训练的投影与融合。Novel query loader 缺失，`image_size=518` 不能证明其增强与表 2 一致。需核实是否固定 support、query 采样及增强何时执行。 |
| 适配开关和随机性 | 直接运行微调入口的 PGCL 默认 1.0，DN、深层查询引导和特征残差需要对应开关。还需确认 logits 分支、解码器解冻层数、CE/focal 和是否启用可选残差。Novel `--seed` 用于选择 split/产物，入口未显式给模型初始化、Torch RNG 或 sampler 传 seed。作者 run 配置与实际随机性要另行验证。 |
| 完整实验清单 | PDF 不含主结果表和原始汇总数据。需原始补充包、各 K/s 列表、support 标注 ID、启动命令或日志与 checkpoint 来源，才能给每项结果定正式配置。 |

## 数据、依赖和权重

| 资源 | 主实验需求与当前动作 |
| --- | --- |
| MS-COCO 2017 | 需要 `MS-COCO/{train2017,val2017,annotations}`，标注为 `instances_{train,val}2017.json`。验证 118287/5000 张图、80 类、JSON image_id/category_id 引用及图像存在性。ZIP CRC 通过后才补解压。 |
| DINOv2 | 需要已存在的 `weights/dinov2_vitb14.pth` 与本地 `dinov2-main`。保存哈希，沿用已通过的 GPU 验证。 |
| DINO 4-scale | 正式 novel 阶段需要相应 base detector。代码查找 `DINO_models/checkpoint0033_4scale.pth`（也探测 0023、0011）。这些候选是代码默认的初始化文件名，作者正式初始化和 base 产物未确认。先盘点本地，核实来源、配置、哈希和类别暴露，再补缺。 |
| CLIP | 固定六视图仍需要 CLIP ViT-B/16。文本脚本默认本地 `openclip/vit_base_patch16_clip_224.openai/open_clip_pytorch_model.bin`，也可显式传 `--clip-pretrained` 本地文件。确认现有缓存和 OpenAI 权重来源。此路径下的 `.bin` 未被当前 `.gitignore` 覆盖，避免把它纳入提交。 |
| Qwen | PDF 的固定类别描述路径不需要 Qwen。`support_crops` + `six_view` 且没有 `--skip-vlm` 时才生成 Qwen 描述，默认 `Qwen3-VL-4B-Instruct/`。独立提取脚本也使用它。 |
| Python/CUDA | 保留既有 Torch/CUDA 环境。主路径核查 PyTorch/torchvision 及 MSDeformAttn、Pillow、NumPy、SciPy（匹配）、pycocotools（COCOeval）、open_clip_torch、timm、addict、yapf 等。根 `requirements.txt` 与 `DINO-main/requirements.txt` 是两个清单，按实际导入逐项核对。后者还列 panopticapi、submitit 等分支依赖；Qwen 相关 transformers / accelerate / qwen-vl-utils 随对应分支核查。内置 DINOv2 用于冻结推理，无需重建其上游训练环境。依赖以 `pip check`、实际入口和最终环境快照为准。 |

## 实验室服务器可立即执行的检查

以下命令不训练、不下载，也不覆盖已有解压文件。先核对路径确实位于健康磁盘，解压前检查空间和 inode。

```bash
conda activate ztfd
cd /home/qiuzl/lab_ztfd
git rev-parse HEAD
realpath MS-COCO weights
df -h . MS-COCO weights
df -i . MS-COCO weights
python -m pip check
nvidia-smi
python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda); x=torch.ones(2, device="cuda"); print(torch.cuda.get_device_name(), (x @ x).item())'
find weights DINO_models openclip -type f \( -name '*.pth' -o -name '*.bin' -o -name '*.safetensors' \) -print 2>/dev/null
sha256sum weights/dinov2_vitb14.pth
```

```bash
cd /home/qiuzl/lab_ztfd
for archive in train2017 val2017 annotations_trainval2017; do
  unzip -tq "MS-COCO/${archive}.zip" || break
done
```

三个 ZIP 都通过且磁盘空间足够时，对缺失或未完成的目录使用 `unzip -nq MS-COCO/<已有压缩包>.zip -d MS-COCO` 补解压。若现有文件疑似损坏，先定位具体文件并核对 ZIP 内容。随后执行下面的标注引用和数量检查。

```bash
cd /home/qiuzl/lab_ztfd
python - <<'PY'
import json
from pathlib import Path

root = Path("MS-COCO")
for split, expected in (("train2017", 118287), ("val2017", 5000)):
    data = json.loads((root / "annotations" / f"instances_{split}.json").read_text())
    images = {image["id"]: image["file_name"] for image in data["images"]}
    categories = {category["id"] for category in data["categories"]}
    missing = [name for name in images.values() if not (root / split / name).is_file()]
    assert len(data["images"]) == len(images) == expected, (split, len(images))
    assert len(categories) == 80, (split, len(categories))
    assert not missing, (split, len(missing), missing[:10])
    assert all(ann["image_id"] in images and ann["category_id"] in categories
               for ann in data["annotations"]), split
    print(split, len(images), "images", len(data["annotations"]), "annotations")
PY
```

## 下一轮工作与验收

1. 先验证服务器已有数据及环境，同时查找作者原始 code/data supplement、划分 JSON、主论文表格及日志。获取到文件后记录来源和 SHA256，与当前分支核对。
2. 若未找到原始模块，提交单独的最小兼容实现 PR。使用现有划分测试，并核查每组 K/s 的类别、每类框数、标注无重复、固定输入可重复生成、标签往返映射及 bbox 格式。DINO upstream 的 `datasets` 应可继续从子进程独立加载。
3. 核实 base 初始化和训练计划。补齐实际缺少的 DINO/CLIP 权重，验证 checkpoint 键匹配、类别顺序和冻结范围。先在实验室使用最小 COCO smoke 数据、独立输出路径，验证 DINO → 原型 → 单次适配 → 可读 checkpoint → 预测/COCOeval 的完整链。对 3090 记录峰值显存和耗时，遇到资源不足再定位具体阶段及其影响。
4. 锁定正式配置和原始 K/s 矩阵，再运行 base 全量、K/s 原型与 30 轮适配及完整 novel val。对每组保存 log、split / checkpoint 哈希、配置、预测和 summary，汇总各 seed，逐行比较论文。Smokes 与不确定配置产生的结果注明用途。当前待核对的正式 GPU 命令应在模块与作者配置确认后落地，避免把包装器默认值直接当成论文参数。

本次仅新增 `AGENTS.md`（范围、环境和提交规则）及本文件（证据、函数契约、服务器检查命令与复现顺序）。运行逻辑和实验设置未变。
