# ZTFD 项目复现交接说明（SSH + 桌面版 Codex）

更新日期：2026-12-14

本版替代此前“本地修改 → GitHub → 服务器运行”的交接方案。用户已确认桌面版 Codex 可以直接帮助修改代码；当前以实验室 SSH 工作区为主要开发与实验环境。

## 1. 当前目标与工作边界

当前唯一目标：复现作者原始 ZTFD 论文实验，获得可运行、可验证的实验流程及真实评估结果。现阶段不加入本人硕士论文创新点，不将其他论文的方法混入作者算法，不擅自改变实验协议或核心模型结构。

可以直接修改实验室服务器项目代码、补齐必要模块、修复兼容性问题和执行必要测试。每次修改需说明原因、涉及文件、测试结果和对实验可比性的影响。若作者未公开某部分实现，必须明确区分自行重建与作者原始实现；不能将重建结果直接宣称为严格复现。

## 2. 项目位置与最新开发模式

- 作者仓库：https://github.com/Brutcher/ZTFD.git
- 本人仓库：https://github.com/ZinniaFA/ZTFD.git
- 已知主分支：main（实际当前分支需检查）。
- 实验室 Linux 服务器项目：`/home/qiuzl/lab_ztfd`，Linux 用户 `qiuzl`，主机名 `3090`。
- Windows 本地备用项目：`D:\jun\graduation_project\ZTFDcode\ZTFD`。
- 当前使用 VSCode Remote-SSH + 桌面版 Codex，用户已确认 Codex 可以直接帮助修改代码。
- SSH 服务器是主要开发与运行环境，GitHub 负责版本管理、备份与同步。本地 Windows 轻量环境仅作为备用。

新工作流：Codex 读取服务器项目 → 修改服务器代码 → 在服务器 ztfd 环境执行测试 → 分析真实输出 → 继续修复 → 检查 Git diff → 经用户确认后 commit/push。

同一服务器工作区内的修改可以直接运行，不必每修改一次就先 push 再 pull。仅当 GitHub 或另一端有新提交时，才需要安全同步。不要同时在本地和服务器修改相同文件。

注意：虽然用户确认 Codex 可以直接修改代码，但不能仅凭此认定 Codex 的终端一定运行于远程 Linux，或具备任意 SSH/命令执行权限。接管时先确认实际工作区、终端及文件读写权限。如果终端在 Windows，明确区分本地和远程命令；无法直接执行远程命令时请如实说明，并给出用户可在 SSH 终端执行的命令。不得把本地测试当成服务器测试。

## 3. 实验环境（无需重复配置）

| 项目 | 实验室 Linux（主环境） | 本地 Windows（备用） |
|---|---|---|
| Conda 环境 | ztfd | ztfd |
| Python | 3.10.22 | 最初为 3.11.18，最终版本待核实 |
| PyTorch / Torchvision | 2.7.1+cu118 / 0.22.1+cu118（此前安装方案，需复核） | CPU 开发环境已配置，版本待核实 |
| GPU | RTX 3090，24GB 显存 | 不要求 |
| CUDA Toolkit | 11.8（nvcc 11.8.89） | 不要求 |
| NVIDIA 驱动 | 550.54.14（此前检查） | 不作为实验依据 |
| GCC / G++ | 11.4.0 | 不要求 |
| 内存 | 125 GiB | 不作为实验依据 |
| 用途 | 直接修改代码、训练、推理、评估 | 备用代码阅读及轻量测试 |

服务器 Conda 已安装于 `/home/qiuzl/miniconda3`，环境路径为 `/home/qiuzl/miniconda3/envs/ztfd`。新终端可能默认进入 base，需要激活 ztfd。先执行以下 Linux SSH 命令核实，不要重新安装整个环境：

```bash
hostname
whoami
cd /home/qiuzl/lab_ztfd
pwd
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ztfd
which python
python --version
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda); print(torch.cuda.is_available())"
python -m pip check
nvidia-smi
nvcc --version
df -h /home
```

本地 Windows 解释器此前位于 `D:\allapp\anaconda3\envs\ztfd\python.exe`。用户已确认本地轻量环境配置完成（包括此前讨论的 panopticapi），但现在不必重复配置，也不必将 Windows Conda 环境复制到服务器。服务器上的 panopticapi 是否已安装仍需按实际实验依赖核实。

## 4. 实验室服务器已完成事项

- 已克隆项目并建立 `ztfd` Conda 环境，完成主要依赖配置及实际 GPU 运算验证。
- DINO 自定义 CUDA 算子 MultiScaleDeformableAttention 已成功编译、导入并测试。
- DINO 算子测试：双精度和单精度前向对比通过；D=30、32、64、71、1025、2048、3096 的梯度检查全部为 True。注意测试已使用 fast_mode 和非确定性容差，并非原封不动的原始测试设置。
- DINOv2 ViT-B/14 权重已下载并通过实际 GPU 前向验证。
- MS-COCO 2017 三个压缩包已下载，尚未确认完整性及解压状态。
- 已配置 Git 用户身份、远程仓库和 .gitignore，并完成环境适配代码的 commit/push（用户确认同步完成）。
- Git HTTPS 曾出现 HTTP/2 framing layer 错误，服务器项目切换 HTTP/1.1 后用户确认同步成功。

服务器 `/data` 所在机械硬盘此前出现不可恢复读取错误及 EXT4 错误，不用于本项目；使用 `/home/qiuzl` 下的健康 NVMe 分区，运行前检查剩余空间。不进行系统级升级、磁盘修复或其他用户文件操作。

## 5. 已修改的代码及提交

最近一次已知提交说明：`Fix DINO CUDA compatibility and add gitignore rules`。

| 文件 | 修改目的 |
|---|---|
| `DINO-main/models/dino/ops/src/cuda/ms_deform_attn_cuda.cu` | 将相关 AT_DISPATCH 的 `value.type()` 替换为 `value.scalar_type()`，解决 PyTorch 2.7.1 编译兼容性问题 |
| `DINO-main/models/dino/ops/test.py` | gradcheck 增加 `fast_mode=True`、`nondet_tol=1e-8`，处理梯度检查显存不足及非确定性问题 |
| `.gitignore` | 排除实际数据集、权重、编译产物等大型或本地生成文件 |

上述是根据此前复现过程记录的修改，请通过 Git 历史及当前文件核实，不要重复修改已经修好的内容。此前提交统计为 3 files changed, 44 insertions, 3 deletions。

## 6. 数据集及模型权重状态

以下路径均相对于实验室服务器项目根目录，本地 Windows 不需要复制这些资源。

| 资源 | 当前状态 |
|---|---|
| `MS-COCO/train2017.zip` | 下载完成（约18 GiB） |
| `MS-COCO/val2017.zip` | 用户确认下载完成 |
| `MS-COCO/annotations_trainval2017.zip` | 下载完成 |
| `weights/dinov2_vitb14.pth` | 已下载（331 MB）并验证 |
| `DINO_models/checkpoint0033_4scale.pth` | 代码引用的默认路径；尚无完成下载的证据，需确认实验是否需要及权重来源 |
| CLIP ViT-B-16 / openai | 代码中发现的默认文本编码器配置；权重未确认 |
| `Qwen3-VL-4B-Instruct` | 代码中发现的默认模型路径；权重未确认 |
| `CDFSOD-benchmark/FISH/annotations/1_shot.json` | 早期准备检查显示缺失，随后用户在 Windows 下载 FISH.tar.gz；是否上传、解压及是否属于正式论文复现范围待确认 |

DINOv2 验证输入为 `[1,3,224,224]` 随机张量，输出如下：

```text
feature_map    torch.Size([1, 768, 16, 16])
global_feature torch.Size([1, 768])
attention_map  torch.Size([1, 1, 16, 16])
```

当时 xFormers 不可用仅产生警告，未阻止该次前向测试；不能据此保证全部训练路径均兼容。

不要仅凭仓库存在 CDFSOD 脚本或 FISH 检查工具，就认定作者正式论文必须执行跨域实验。首先核对论文、补充材料和实际调用链。不要把本人拟开展的跨域创新研究混入当前复现。

## 7. 已知阻塞：缺失自定义 datasets 模块

早期服务器检查发现项目根目录没有 `datasets/`，搜索也没有找到以下被脚本引用的文件：

- `datasets/coco_fsod.py`：`prepare_coco_fsod_splits`、`coco_voc_novel_category_ids`
- `datasets/cdfsod_query.py`：`CDFSODQueryDataset`、`MixedDomainEpisodeSampler`
- `datasets/cdfsod_support.py`：`CDFSODSupportSet`
- `datasets/fish_support.py`：`load_fish_support_batch`

需重新检查当前仓库状态、Git 历史、作者公开说明、导入路径和测试文件。注意 `DINO-main/datasets/` 与根目录自定义 `datasets/` 不一定相同，也不能用 pip 安装 Hugging Face datasets 来替代作者自定义模块。

如果确实缺失，优先获取合法可用的作者原实现；无法获取时，按照正式实验需要、调用接口和测试重建最小必要模块，明确假设、标注格式、类别划分、采样规则、随机种子及潜在差异。优先解决正式实验主线，不必一开始补全所有辅助脚本。

## 8. 建议优先阅读的项目内容

以下文件均在此前目录或搜索输出中出现，是否为正式实验入口仍需通过代码及论文确认：

- `TechnicalSupplement2027.pdf`：仓库补充材料。
- `CameraReady2027.pdf`：此前用户提供过的正式论文，不确定是否在本地项目中；如缺失，请提示本人提供，不得凭文件名推断论文内容。
- `requirements.txt`、`prompts.md`、`.gitignore`。
- `scripts/prepare_coco_fewshot.py`、`scripts/prepare_coco_fsod_splits.py`。
- `scripts/build_coco_base_prototypes.py`、`scripts/build_coco_novel_prototypes.py`、`scripts/build_visual_prototypes.py`、`scripts/build_text_prototypes.py`。
- `scripts/train_dino_fsod_base.py`、`scripts/train_dino_fsod_base_prototype.py`、`scripts/finetune_dino_fsod_novel.py`、`scripts/evaluate_dino_fsod_coco.py`。
- `scripts/run_dino_fsod_seed_sweep.py`、`scripts/run_ztfd_ablation.py`。
- `scripts/train_cdfsod.py`、`scripts/evaluate_cdfsod_nap.py`：仅在核实相关性后纳入复现路线。
- `models/`、`engine/`、`losses/`、`tests/`、`DINO-main/`、`dinov2-main/`。

## 9. Git 管理和服务器实验执行规则

在服务器开始工作前进行只读检查（Linux Bash）：

```bash
cd ~/lab_ztfd
git remote -v
git status -sb
git log -5 --oneline
git rev-parse --short HEAD
```

确认 origin 为本人仓库，核实此前环境兼容性提交是否存在。需要检查远程更新时使用 `git fetch origin`，仅在工作区状态允许且用户同意同步时执行 `git pull --ff-only origin main`。若存在本地修改或分支分歧，先报告，不强制覆盖。不得使用 force push、git reset --hard、git clean -fdx 处理普通同步问题。

Codex 可直接修改当前服务器项目文件，无须每次经 GitHub 中转。修改后检查 `git diff` 和 `git status --short`，说明修改原因和测试结果。经本人确认后再明确暂存文件、commit、push。未经确认不提交或推送。

严禁提交实际数据集、模型权重、Conda 环境、CUDA 编译产物、训练 checkpoint、API Key、SSH 密钥或其他凭据。保留根目录 `datasets/` 源代码的跟踪能力。对于已跟踪文件，.gitignore 不会自动取消跟踪。仓库此前为公开仓库，上传论文材料或未发表创新内容前注意授权及可见性；交接文件含内部路径，建议仅保存在工作区，不默认提交。

### 实验执行要求

- 使用 `ztfd` 环境，不在 base 中安装实验依赖；新增依赖先确认必要性和版本，避免无故升级 PyTorch/CUDA。
- 修改 CUDA 源码后需重新编译并验证；仅修改普通 Python 代码通常无需重新编译。
- 实验前检查 GPU 占用与 /home 可用空间，避免影响其他实验室用户。不得操作故障 `/data` 盘或其他用户文件。
- 优先运行小规模冒烟测试及相关单元测试，再按论文配置开展完整实验。长时间训练、较大下载和大规模解压前说明资源需求并征得用户确认。
- 长任务可使用已有 tmux/screen 会话或新建专用会话，保存日志、实验配置、随机种子、提交号和 checkpoint 路径。不要终止他人的任务。SSH 断开不等于实验一定停止或一定继续，取决于任务启动方式。
- 未执行的命令不得声称执行成功，未跑出的结果不得编造；每次报告失败原因、实际日志及后续修复方案。

## 10. 交给 Codex 的第一项任务

请基于本文件接管现有服务器项目，先检查再推进，不要从头安装环境或重新克隆项目：

1. 确认 Codex 实际读取和修改的是 `/home/qiuzl/lab_ztfd`，核实终端是否在 Linux SSH 环境、当前 Git 状态和 Python 解释器。
2. 检查已下载的 COCO 压缩包、实际解压目录、标注文件和权重文件；核实 DINO CUDA 扩展可导入及 GPU 可用。无需重复下载已存在的资源。对压缩包完整性和解压等耗时操作先说明计划。
3. 阅读正式论文（如可用）、`TechnicalSupplement2027.pdf`、实验入口、参数和相关测试，区分正式论文实验与辅助可视化、文档生成及其他实验脚本。不要自行假设跨域实验是论文主线。
4. 梳理作者实际实验任务、数据集、权重、类别划分、shot 数、随机种子、训练/微调/评估步骤与指标，指出来源文件；无法确认的标记待核实。
5. 核实项目根目录缺失的 `datasets` 自定义模块及其他依赖。优先寻找作者合法可用的原实现，必要时根据调用接口和测试提出最小重建方案，明确其与原始实现的区别。
6. 创建或更新 `AGENTS.md`（长期工作规则）和 `REPRODUCTION_PROGRESS.md`（动态进度记录），保留已有内容。记录真实命令、版本、Git commit、输出、失败原因及下一步；不要重复创建文档。
7. 根据检查结果给出明确的复现顺序和第一个可执行任务。允许直接修复必要的兼容性问题并执行小测试；暂不大规模改写核心算法，不直接启动完整训练。需要用户确认的操作先提出。

全程中文说明。不要把历史记录视为对当前服务器的实时验证。现阶段仅复现作者实验，不考虑本人创新点。当前尚未有完整训练及最终评估成功的证据。
