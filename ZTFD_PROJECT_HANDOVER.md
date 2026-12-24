# ZTFD 项目交接说明

更新日期：2026-12-24

## 1. 当前项目阶段

基线复现已进入创新点验证阶段。开始设计前先阅读 [main 的创新点失败案例](https://github.com/ZinniaFA/ZTFD/blob/main/创新点失败案例.md)。

- `main` 保存稳定基线与统一研究记录。创新实验的代码起点为 `4637f2d`，与服务器记录的 `1f88e2a` 仅有文档差异。
- `feature/glsp` 已停止，保留代码与实验记录，详见案例 001。
- `feature/phnr` 用于原型引导的难负例挖掘与自适应排序学习。当前处于准备阶段，尚无实验结果。

不再单独开展非必要的基线实验。

## 2. 当前开发方式

采用 ChatGPT + 本地 VSCode + 云端 VSCode Remote-SSH 的工作方式。

- ChatGPT：负责技术分析、代码方案、实验设计及结果分析。
- 本地 VSCode：根据 ChatGPT 提供的代码及指导进行修改。
- GitHub：负责版本管理及本地与云端代码同步。
- 云端 VSCode Remote-SSH：负责服务器环境操作、GPU 训练、推理及评估。

本地和云端 VSCode 可同时使用。必要时直接通过 SSH 上传代码，不强制每次经过 GitHub。

不再依赖桌面版 Codex 或 codex-with-chatgpt 连接服务。

## 3. 项目路径

- 本人 GitHub：https://github.com/ZinniaFA/ZTFD.git
- 作者仓库：https://github.com/Brutcher/ZTFD.git
- 云端项目目录：/home/qiuzl/lab_ztfd
- Conda 环境：ztfd
- Python：3.10.22
- PyTorch：2.7.1+cu118
- CUDA Runtime：11.8
- GPU：RTX 3090 24GB

优先复用现有环境，不重新安装整个项目。

服务器使用 /home 分区，不使用此前存在故障的 /data 磁盘。

## 4. 基线实验完成情况

已完成1、2、5、10-shot实验。

每种 Shot 包含：

- 10组完整 Z-Prototype 实验。
- 10组 Without Zentropy 消融实验。

共80组正式实验。

| Shot | Z-Prototype mAP | Without Zentropy mAP |
|---|---:|---:|
| 1 | 14.0514 | 13.5410 |
| 2 | 19.6337 | 18.8605 |
| 5 | 28.0556 | 26.9165 |
| 10 | 30.7662 | 30.3369 |

详细实验结果见 REPRODUCTION_PROGRESS.md。

## 5. 基线代码版本

根据2026-12-23服务器 Git 状态：

- 分支：main
- Commit：1f88e2a
- 提交说明：Fix training random seed and record Zentropy ablation results

该提交是当前服务器已记录的基线代码版本，实际各实验启动版本仍需与日志核对。

## 6. 重要资源

- MS-COCO/
- DINO_models/checkpoint0033_4scale.pth
- weights/dinov2_vitb14.pth
- openclip/
- outputs/

正式实验输出目录：

outputs/ztfd_{shot}shot_seed{seed}_seedfixed/

其中包含 zentropy_z5 和 without_zentropy 对照实验。

数据集、权重、原型及正式实验结果均保留在服务器，不上传至 GitHub。

## 7. 后续创新点研究

以当前可运行的 Z-Prototype 为基线开展两个创新点。

创新点必须明确：

- 基线模型存在的问题。
- 提出的改进方法。
- 修改的代码文件及模型模块。
- 实现方案。
- 实验配置及评价指标。
- 与基线的公平对比结果。

先开展小规模验证，确认有效后再运行正式多 Seed 实验。

创新点实验采用独立分支及输出目录，避免覆盖基线结果。

## 8. 工作与管理规范

长期工作规范见 AGENTS.md。

历史复现过程、环境修改、实验结果和已知局限见 REPRODUCTION_PROGRESS.md。

每次修改或运行实验前后，应明确操作的是本地 Windows 项目还是云端 Linux 项目，并检查版本同步状态。

所有实验结论必须来源于真实运行结果。