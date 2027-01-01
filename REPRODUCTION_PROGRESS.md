# ZTFD 实验复现进度

## 2026-12-14 接管基线

完整读取 ZTFD_SSH_CODEX_HANDOVER.md。pwd -P、hostname、id -un、uname -s 确认服务器 3090、Linux、qiuzl、项目根路径 /home/qiuzl/lab_ztfd。git status -sb、git remote -v、git log -5 --oneline 显示 main、本地跟踪引用 origin/main 同指 a687665，origin 为 ZinniaFA/ZTFD。本次未刷新远端引用。接管前仅交接文档未跟踪。git show --stat HEAD 与交接的三文件兼容性提交吻合。

默认 Python 为 base 3.14.10。显式使用 ztfd 的 Python 3.10.22 导入 torch、torchvision、MultiScaleDeformableAttention 成功，版本 2.7.1+cu118、0.22.1+cu118、CUDA runtime 11.8。python -m pip check 通过。沙箱内 torch.cuda.is_available() 为 False。宿主机 nvidia-smi 查询成功，RTX 3090 24576 MiB，已用 5662 MiB，驱动 550.54.14。当前仅核实设备和扩展导入，GPU 算子数值验证与 DINOv2 前向见历史交接。df -h /home 显示 NVMe 可用 311G。

用 zipfile.ZipFile.namelist() 读取三个 ZIP 中央目录，训练和验证图像包分别有 118288、5001 条（含目录），标注包 6 条，含两份 instances JSON。项目 MS-COCO 下只有 ZIP。未全包 CRC 检查或解压。weights/dinov2_vitb14.pth 为 331M。默认 DINO_models/checkpoint0033_4scale.pth 缺失，用于外部检测器初始化；要核实其训练类别及与 base checkpoint 的关系。CLIP ViT-B/16 用于文本编码，常见用户缓存目录缺失，其他位置待核。按补充材料先用六视角模板，暂无依据下载 Qwen 或 FISH。

## 协议及代码路径

依据 TechnicalSupplement2027.pdf A–C、scripts/prepare_coco_fsod_splits.py、tests/test_coco_fsod_splits.py、scripts/run_dino_fsod_seed_sweep.py 及微调入口。正文 CameraReady2027.pdf 在项目未找到，公开检索未获得正文。作者公开仓库为 https://github.com/Brutcher/ZTFD 。当前核对范围为补充材料和主入口调用链，核心实现逐项审计仍待完成。

1. COCO 2017 有效标注按 60 base、20 novel 划分，补充材料列出的 novel 类对应测试中的 VOC 20 类。train2017 base 用于训练，train2017 novel 每类无放回抽取 K 个框，val2017 novel 用于评估。文中同时给出按种子排列类别的公式和提交实验的明确名单，须用原始 split 核定种子的作用。划分脚本默认 K=1/2/3/5/10/30、seed=0–9、最小面积 1、排除 crowd，正式表格组合待正文核对。
2. 从 base-trained DINO 4-scale 出发，冻结 DINOv2 ViT-B/14 和 CLIP ViT-B/16。支持框 RoIAlign、Z-Entropy 净化及 Sinkhorn 聚合形成视觉原型，六视角文本去除一个 PCA 分量后引导子原型融合。融合原型影响查询排序、初始化与分类。补充材料表 2 给出 15 个视觉子原型、900 queries、AdamW、学习率 1e-5、权重衰减 1e-4、30 epochs × 300 iterations、batch 1。
3. 按 shot、seed 微调并在 novel_val 评估。阈值 0.001、NMS 0.5、最多保留 100 个检测。保存 COCO mAP、AP50、AP75、APs/m/l 和各 seed 结果。sweep 可汇总均值和样本标准差。
4. sweep 默认子原型数为 10，final preset 未改成 15；分类输出默认 zhang；微调入口支持 --base-checkpoint，但 sweep 未传递该参数。正式运行前须审计分类分支和检测器初始化，避免用未验证的配置比较论文。补充材料只支持 COCO 主线。部分 COCO 入口确实导入 cdfsod_query，需解决共享加载器依赖。

## 阻塞与下一项实验

git log --all -- datasets 无记录，根目录缺 datasets。用 ztfd Python 执行 scripts/prepare_coco_fsod_splits.py --help 在第 10 行导入失败，ModuleNotFoundError: No module named 'datasets'。python -m pytest -q tests/test_coco_fsod_splits.py 由于环境缺 pytest 未收集测试。pytest 仅是测试运行器。未安装依赖、未生成正式 split。

优先查找作者代码与数据补充包中的 datasets/coco_fsod.py 或发布的逐 seed 标注。获取原件后先通过 tiny fixture，再从已有标注 ZIP 读取 instances 做 1-shot、seed 0 数据冒烟：60/20 不交叠、20 类各一框、图像和类别引用有效、同种子 annotation ID 可重复，若有作者文件逐项比对。只需标注即可验证这一阶段。若无法取得原件，标记重建并披露候选排序、面积、crowd、随机数生成器及差异。随后核实 base 权重与分类分支，再进行单 batch 训练及微型评估。当前没有正式训练或 AP 结果。

本轮只新增项目规范和本进度文件，未修改实验代码。

## 2026-12-14 Codex with ChatGPT 安装

依据用户指定仓库及其 skill/SKILL.md，克隆至 ~/codex-with-chatgpt，版本 0.1.3，提交 535a07d。复用 VS Code 提供的 Node.js 24.22.3，安装 Corepack、cloudflared 2026.12.0 及用户级技能，核对实际路径。corepack pnpm install 和 corepack pnpm build 成功。已保存自动配置偏好，选用免登录的临时地址。本次 corepack pnpm exec vitest run tests/mcp-integration.test.ts -t 'read_file returns hello.txt' 通过 1 项。c2c setup 多次未取得可用地址，doctor 本机检查通过。本会话无内置浏览器控制工具，待完成 ChatGPT 配对并验证从聊天中读取实际项目文件。本次为工具安装，无可比较的论文实验指标。

## 2026-12-14 COCO 数据准备及划分模块重建

### 开发方式调整

当前采用 ChatGPT 辅助代码分析与编写、本地 VSCode 修改代码、GitHub 同步、实验室 Remote-SSH 服务器运行实验的开发模式。

### 环境与数据检查

- 本地及服务器此前确认同步至 commit c6601d5。
- Python 3.10.22、PyTorch 2.7.1+cu118、CUDA 11.8。
- RTX 3090 GPU 可正常识别。
- 先导入 torch 后，MultiScaleDeformableAttention 成功导入。
- MS-COCO 2017 下载及解压完成。
- train2017 共 118287 张图片，val2017 共 5000 张图片。
- 原始 instances 标注文件均存在。
- 数据解压后 /home 剩余空间为 268G。

### 代码修改

新增 datasets/__init__.py 和 datasets/coco_fsod.py。

由于作者公开仓库缺少自定义 COCO FSOD 数据划分模块，依据作者现有脚本及单元测试进行最小功能重建。

本地单元测试结果：2 passed in 0.08s。

### 服务器实测结果

执行 scripts/prepare_coco_fsod_splits.py，参数为 --coco-root MS-COCO --shots 1 --seeds 0。

- Base 类别：60。
- Novel 类别：20。
- Base 训练集：98458 张图片，364445 个标注框。
- Novel 验证集：4031 张图片，20950 个标注框。
- Novel 1-shot seed 0 支持集：20 张图片，20 个标注框。

当前实现标识：reconstructed_voc20_v1。

类别划分采用 fixed_voc20，采样采用 sorted_ids_random_sample。

### 实验可比性

当前数据划分模块属于自行重建实现，不是作者原始实现。尚未核对作者实际 split 文件，暂不将生成结果视为严格复现。

### 后续任务

1. 验证生成标注文件的类别、图片引用和每类标注数量。
2. 验证同一随机种子的采样结果可重复。
3. 核实 DINO base 权重来源及初始化协议。
4. 准备 CLIP 文本编码器权重。
5. 检查模型训练入口及其他缺失的数据加载模块。
6. 开展单 batch 训练及小规模评估测试。

目前尚无正式模型训练结果及 AP 指标。
## 2026-12-14 Base 验证集补充

### 代码修改

- 修改 datasets/coco_fsod.py，新增 base_val.json 生成逻辑。
- 补充 tests/test_coco_fsod_splits.py 中的 Base 验证集测试。
- 代码已同步至实验室服务器。

### 服务器实际运行结果

- Base 类别：60。
- Novel 类别：20。
- Base 训练集：98458 张图片，364445 个标注框。
- Base 验证集：4167 张图片，15831 个标注框。
- Novel 验证集：4031 张图片，20950 个标注框。
- Novel 1-shot seed 0 支持集：20 张图片，20 个标注框。

四个数据划分文件均已成功生成。

### 当前状态

COCO 数据划分重建流程已跑通，当前采用 fixed_voc20 协议，尚未确认与作者原始 split 完全一致。

进入模型权重准备阶段，优先检查 CLIP ViT-B/16 依赖与权重，同时核实 DINO 4-scale 初始化权重及 Base 训练协议。

目前尚未开始正式模型训练，暂无 AP 实验结果。
## 2026-12-14 CLIP 模型权重准备

- OpenCLIP 依赖导入成功，无需重新安装。
- 服务器访问 Hugging Face 失败，采用本地下载、SSH 上传的方式准备权重。
- 权重路径：`openclip/vit_base_patch16_clip_224.openai/open_clip_pytorch_model.bin`。
- CLIP ViT-B/16 模型成功加载。
- CPU 文本特征提取测试通过，输出维度为 torch.Size([3, 512])。
- 特征维度及有限数值检查通过。
- .gitignore 新增 /openclip/ 忽略规则，模型权重不参与 Git 版本管理。

当前 DINOv2 和 CLIP 权重均已准备并完成基础功能验证。

下一步：核实 DINO 4-scale 初始化权重及 Base 训练协议。
## 2026-12-16 DINO 基础检测器冒烟测试

### 已完成事项

- ResNet-50 ImageNet 预训练权重下载、上传及 CPU 前向验证。
- 修改 DINO Backbone，实现可选的本地预训练权重加载。
- DINO Backbone 权重一致性检查及三尺度特征提取测试通过。
- Base-only COCO 数据目录准备完成。
- 补充 addict、yapf 和 OpenCV 等运行依赖。
- DINO 完整训练入口及配置加载验证通过。

### 单 Batch 冒烟测试实测结果

- 模型：DINO 4-scale + ResNet-50。
- 模型参数量：46893182。
- Object Queries：900。
- Base 训练集图片数量：98458。
- Batch Size：1。
- 输入尺寸：[1, 3, 400, 533]。
- 分类输出：[1, 900, 91]。
- 边界框输出：[1, 900, 4]。
- loss_ce：1.130631。
- loss_bbox：0.372162。
- loss_giou：0.515683。
- Total Loss：40.931572。
- Gradient Norm：74.164825。
- 单次迭代耗时：0.794 秒。
- 峰值已分配 GPU 显存：1.286 GiB。

完整前向计算、损失计算、反向传播及优化器更新全部通过。

### 临时文件记录

scripts/smoke_test_dino_base.py 为临时训练验证脚本，后续复用进行多 Batch 测试，待正式训练流程稳定且确认无依赖后删除。

### 下一步

开展多 Batch 连续训练、正式尺寸显存测试、小规模评估及 checkpoint 保存恢复验证。

当前尚未开始正式 Base 训练，尚无可与论文比较的 AP 指标。当前 ImageNet 初始化与数据划分均属于复现重建方案，仍需核实与作者原始协议的差异。
## 2026-12-16 DINO 多 Batch 训练及断点续训验证

### 多 Batch 测试结果

三组实验均完成50次参数更新，NaN/Inf 检查全部通过。

| 指标 | 小尺寸 BS1 | 原始尺寸 BS1 | 原始尺寸 BS2 |
|---|---:|---:|---:|
| 迭代次数 | 50 | 50 | 50 |
| 前10次平均 Loss | 48.868912 | 60.980915 | 51.094711 |
| 后10次平均 Loss | 54.448786 | 56.081520 | 60.129330 |
| 平均端到端迭代耗时(s) | 0.200 | 0.260 | 0.337 |
| 吞吐量(images/s) | 5.01 | 3.85 | 5.94 |
| 峰值已分配显存(GiB) | 1.740 | 3.753 | 7.702 |
| 峰值预留显存(GiB) | 2.146 | 5.855 | 12.105 |

### 作者原始训练入口验证

- DINO-main/main.py 训练流程运行成功。
- Debug 模式下 COCO AP 评估流程正常执行。
- Checkpoint 成功保存，文件大小约536M。
- 模型配置及训练日志正常保存。
- Debug 模式 AP 为0，不作为正式实验结果。

### 断点续训验证

- 成功从 Epoch 0 恢复至 Epoch 1。
- Saved epoch: 1。
- Next epoch: 2。
- Epoch 0 Train Loss: 49.84654261271159。
- Epoch 1 Train Loss: 53.32760518391927。
- CHECKPOINT RESUME TEST PASSED。

### 临时文件清理

本阶段验证工作已完成，计划删除：

- scripts/smoke_test_dino_base.py
- outputs/smoke_dino_official/

保留正式实验所需代码、数据入口、预训练权重及实验记录。

### 下一阶段

启动 DINO Base 60 类完整训练，采用 ImageNet ResNet-50 初始化、Batch Size 2、10 Epoch、Seed 42。

当前初始化及数据划分属于复现重建方案，尚未确认与作者原始实验协议完全一致。
## 2026-12-17 作者实验协议确认及原始数据划分恢复

### 作者确认事项

- 论文正式小样本实验直接使用官方完整 DINO 4-scale 检测器权重进行 Novel Few-Shot 训练。
- 无需额外进行 Base 60 类检测器训练。
- 官方初始化权重为 DINO_models/checkpoint0033_4scale.pth。
- 作者原先训练的 Base 检测器权重已随 AutoDL 实例数据清理而无法取得。
- 已取得作者原始 datasets/coco_fsod.py。

### 数据划分代码恢复

使用作者提供的 coco_fsod.py 替换此前自行重建的版本。

主要差异：

- 作者采用 VOC 类别名称及别名映射确定 Novel 类别。
- 作者保留原始候选标注顺序，使用 random.shuffle 后截取前 K 个实例。
- Base 和 Novel 验证集保留 Crowd 标注。
- 自动生成 coco_fsod_splits_summary.json。
- 默认生成 1/2/3/5/10/30-shot、seed0-9 共60组支持集。

之前生成的支持集不再作为正式论文复现实验依据，需要重新生成。

### 实验协议说明

使用官方 COCO 完整检测器预训练权重，按照作者确认的协议进行小样本适配，不将该设置描述为严格的 Novel 未见类别训练。

### 清理计划

此前自行训练的 Base 检测器权重效果不符合预期，且不再属于论文正式复现路线。

待官方权重及 Novel 实验流程验证成功后，清理不再需要的 Base 训练输出及相关临时数据入口。

### 下一阶段

1. 恢复作者原始数据划分模块。
2. 重新生成全部 Few-Shot 标注文件。
3. 验证官方 DINO 完整权重。
4. 对齐论文最终超参数。
5. 开展单组 Novel Few-Shot 实验。
6. 开展多 Seed 主实验及消融实验。
## 2026-12-17 官方 DINO 检测器验证成功

使用官方 checkpoint0033_4scale.pth，在完整 COCO val2017 验证集上进行评估。

| Metric | Result |
|---|---:|
| AP | 50.8 |
| AP50 | 68.9 |
| AP75 | 55.2 |
| APS | 34.7 |
| APM | 54.0 |
| APL | 64.7 |
| AR@100 | 73.3 |

实测 AP 为50.8，与此前查阅的官方参考结果50.9基本一致。

当前 DINO 权重加载、模型推理、CUDA 算子及 COCO 评估流程验证通过。

此前自行训练的 Base 检测器不再用于正式论文复现。其低 AP 的具体原因尚未完全确定。

根据作者确认的实验协议，后续直接使用官方完整 DINO 权重进行 Novel Few-Shot 适配。

下一阶段使用作者原始数据划分和 zentropy_z5 配置，首先构建 1-shot、seed2 的视觉及文本原型，随后开展小样本微调及评估。
## 2026-12-17 首组 ZTFD 完整复现实验成功

### 实验配置

- Dataset: MS-COCO
- Shot: 1
- Seed: 2
- Variant: zentropy_z5
- Initialization: official DINO checkpoint0033_4scale.pth
- Novel classes: 20
- Support images: 20
- Support annotations: 20
- Visual subprototypes: 15
- Epochs: 30
- Iterations per epoch: 300
- Batch size: 1
- Learning rate: 1e-5
- PGCL weight: 0.1
- Classification output: zhang
- Text source: category
- GPU: RTX 3090 24GB

### 实验结果

| Metric | Result |
|---|---:|
| mAP | 14.108956 |
| AP50 | 19.779381 |
| AP75 | 14.835528 |
| AP Small | 2.311130 |
| AP Medium | 10.406894 |
| AP Large | 23.091550 |
| AR@100 | 27.3 |

Final training loss: 0.096061

Evaluation images: 4031

Predictions: 403100

### 实验结论

作者原始数据处理模块已恢复。视觉原型、文本原型、Novel 小样本训练以及 COCO Novel 评估全部成功运行。

视觉、文本原型与训练数据的类别 ID 顺序完全一致，原型数值检查通过。

官方 DINO 检测器此前在完整 COCO val2017 上的 AP 为50.8。

首组 ZTFD 实验 mAP 为14.11。论文主实验1-shot的10 Seed平均 mAP 为16.2，目前尚未获得作者相同 Seed 和相同配置下的原始结果，因此暂不判定精度复现是否达标。

### 实验输出

outputs/ztfd_1shot_seed2/

保留正式训练权重、视觉及文本原型、预测结果和实验汇总文件。

### 下一阶段

1. 确认作者同配置、同 Seed 的实验结果。
2. 检查并清理已废弃的 Base 训练输出。
3. 运行 without_zentropy 对照实验。
4. 开展多 Shot、多 Seed 主实验。
5. 汇总复现精度并与论文比较。
## 2026-12-18 Zentropy 消融实验及随机种子控制

### 实验结果

实验设置：MS-COCO Novel、1-shot、seed 2、30 Epoch。

| Metric | With Zentropy | Without Zentropy |
|---|---:|---:|
| mAP | 14.108956 | 14.854970 |
| AP50 | 19.779381 | 20.398011 |
| AP75 | 14.835528 | 15.539052 |
| AP Small | 2.311130 | 4.180833 |
| AP Medium | 10.406894 | 11.133297 |
| AP Large | 23.091550 | 23.017750 |

### 原型一致性检查

- 检查时 Git commit：c03e186。
- 两组支持图片文件一致。
- 类别 ID 顺序一致。
- 文本原型一致。
- 视觉原型维度：[20, 768]。
- 视觉子原型维度：[20, 15, 768]。
- 文本原型维度：[20, 512]。
- 视觉原型平均余弦相似度：0.9999784231185913。
- 视觉原型最低余弦相似度：0.9999261498451233。

### 代码审查发现

1. 原训练入口未完整固定 Python、NumPy 和 PyTorch 随机种子。
2. 实例级 Zentropy 在视觉原型构建 Batch Size=1 时无法计算同类别实例间方差。
3. 1-shot 下的15个视觉子原型由单个归一化原型复制得到。
4. 小目标注意力区域划分可能发生退化，具体影响待验证。
5. masked_zentropy_alpha=0.1 时最终通道权重范围为0.9至1.0，可能是两组视觉原型高度相似的原因之一。

### 本次代码修改

修改 scripts/finetune_dino_fsod_novel.py，在模型初始化之前统一设置 Python、NumPy、PyTorch CPU 与 CUDA 随机种子，并启用 cuDNN 确定性模式。

保持原有数据采样策略、模型架构、Zentropy 参数及评估策略不变。

本地 Python 语法检查通过。服务器运行验证待完成。该修改用于改善实验可比性，不保证全部 GPU 算子逐位确定。

### 下一步

保留原有实验结果，使用独立输出目录重新开展固定随机种子后的 With Zentropy 和 Without Zentropy 对照实验，验证实际性能差异。

## 2026-12-23 Z-Prototype 基线实验总结

### 一、实验完成情况

完成 MS-COCO Novel 20 类小样本目标检测实验。

- Shot 设置：1、2、5、10-shot。
- 随机种子：Seed 0–9。
- 实验模型：zentropy_z5、without_zentropy。
- 完整基线实验：40组。
- Zentropy 消融实验：40组。
- 正式实验总数：80组。
- 分类输出方式：zhang。
- 实验设备：RTX 3090 24GB。

早期未统一固定随机种子的实验不计入正式汇总。

### 二、完整基线实验结果

以下指标为10个随机种子的平均值及样本标准差。

| Shot | mAP | AP50 | AP75 |
|---|---:|---:|---:|
| 1 | 14.0514 ± 2.2264 | 19.8438 ± 3.4235 | 14.7075 ± 2.2264 |
| 2 | 19.6337 ± 4.0884 | 27.7439 ± 5.6604 | 20.5023 ± 4.3163 |
| 5 | 28.0556 ± 3.1693 | 39.8384 ± 4.7575 | 29.1467 ± 3.3133 |
| 10 | 30.7662 ± 2.9443 | 43.3990 ± 5.0354 | 32.0544 ± 2.9150 |

### 三、不同尺寸目标实验结果

| Shot | AP Small | AP Medium | AP Large |
|---|---:|---:|---:|
| 1 | 3.5984 | 11.7495 | 20.5339 |
| 2 | 5.2906 | 16.1421 | 30.6833 |
| 5 | 7.9089 | 23.9412 | 43.0880 |
| 10 | 8.4435 | 26.2777 | 47.4621 |

### 四、Zentropy 消融结果

| Shot | Without Zentropy mAP | With Zentropy mAP | Improvement |
|---|---:|---:|---:|
| 1 | 13.5410 | 14.0514 | +0.5104 |
| 2 | 18.8605 | 19.6337 | +0.7732 |
| 5 | 26.9165 | 28.0556 | +1.1391 |
| 10 | 30.3369 | 30.7662 | +0.4293 |

四种小样本设置下，加入 Zentropy 后平均 mAP 均有提升，但尚未验证统计显著性。

### 五、与原论文结果对比

| Shot | Paper mAP | Reproduced mAP | Difference |
|---|---:|---:|---:|
| 1 | 16.20 | 14.05 | -2.15 |
| 2 | 24.40 | 19.63 | -4.77 |
| 5 | 29.20 | 28.06 | -1.14 |
| 10 | 32.50 | 30.77 | -1.73 |

原论文数据来源为 CameraReady2027 的 Table 1 和 Table 2。

当前复现已完成完整的模型训练、推理及评估流程，实验变化趋势与原论文一致，但尚未实现论文精度的严格复现。初始化权重协议、具体实验配置等可能存在差异，后续论文中需要如实披露。

### 六、正式实验输出目录

outputs/ztfd_{shot}shot_seed{seed}_seedfixed/

正式实验包括：

- zentropy_z5/
- without_zentropy/

各实验目录包含视觉原型、文本原型、模型权重及评估结果等文件。

### 七、基线复现阶段结论

基线模型的核心功能已经跑通，80组正式实验均已获得评估结果，具备硕士论文创新点实验所需的对照基础。

不再单独开展30-shot及其他非必要的原论文复现实验。

后续使用自行复现的 Z-Prototype 实验数据作为创新模型的直接对照基线，保持数据划分、随机种子及其他非创新因素一致。

### 八、最终归档状态

- 正式实验文件完整性：待最终验收。
- 训练日志及运行配置：待最终核对。
- 临时文件清理：待确认。
- 基线代码 Commit ID：待填写。
- GitHub、本地及云端同步：待完成。

完成上述归档事项后，结束独立基线复现阶段，正式进入硕士论文创新点开发与实验阶段。
## 2026-12-23 开发工作方式调整

项目不再采用 SSH + 桌面版 Codex 的工作方式，不再依赖 codex-with-chatgpt 连接服务。

目前采用 ChatGPT + 本地 VSCode + 云端 VSCode Remote-SSH 的开发模式。

ChatGPT 负责论文分析、代码方案、创新点设计、实验设计及结果分析。用户根据 ChatGPT 提供的内容在本地 VSCode 修改代码，通过 GitHub 或 SSH 文件传输同步至云端，并在云端 VSCode 中开展实验。

本地与云端 VSCode 可以同时操作，但需要保持代码版本一致，避免同一文件产生冲突。

此前关于 Codex 安装和连接的内容仅作为历史记录，不再作为当前项目操作规范。

现行工作规范见 AGENTS.md，项目交接说明见更新后的 ZTFD_PROJECT_HANDOVER.md。

## 2026-12-24 创新方案记录迁移

将 [创新点失败案例.md](./创新点失败案例.md) 集中到 main，更新 AGENTS.md 和 ZTFD_PROJECT_HANDOVER.md。GLSP 已停止，PHNR 独立开发。本次只整理文档，未重新训练或评估。

[2026-12-14 早期复现排查记录](https://github.com/ZinniaFA/ZTFD/blob/20516cd6de505a9574f6ac4baf6f6cb7781d97a6/REPRODUCTION_PROGRESS.md) 保留当时的数据缺失、算子验证与协议核查细节。后续已恢复作者数据划分代码，现状以本文件后续日期的实测记录和项目交接说明为准。

## 基线正式实验逐 Seed 结果

- 数据集：MS-COCO Novel 20 类
- Shot：1、2、5、10
- Seed：0–9
- Baseline：zentropy_z5
- 消融模型：without_zentropy
- 正式实验总数：80组
- 指标：COCO mAP（IoU=0.50:0.95）
- 数值单位：%
- 数据来源：服务器正式实验评估 JSON 文件

后续创新点实验应根据相同 Shot、Seed 的 zentropy_z5
结果进行配对比较，不使用 without_zentropy 作为完整基线。

### 1-shot

| Seed | Baseline | Without Zentropy | 差值 |
|---|---:|---:|---:|
| 0 | 9.6830 | 6.0081 | +3.6749 |
| 1 | 15.0379 | 17.2166 | -2.1787 |
| 2 | 18.1698 | 15.3140 | +2.8558 |
| 3 | 15.4216 | 13.5108 | +1.9108 |
| 4 | 13.0190 | 14.8127 | -1.7937 |
| 5 | 13.8788 | 12.0990 | +1.7798 |
| 6 | 13.7030 | 17.9520 | -4.2490 |
| 7 | 14.9876 | 12.6909 | +2.2967 |
| 8 | 14.4275 | 12.1788 | +2.2487 |
| 9 | 12.1859 | 13.6275 | -1.4416 |
| 平均 | 14.0514 | 13.5410 | +0.5104 |

### 2-shot

| Seed | Baseline | Without Zentropy | 差值 |
|---|---:|---:|---:|
| 0 | 20.8167 | 19.4853 | +1.3314 |
| 1 | 25.5338 | 19.0250 | +6.5088 |
| 2 | 21.8882 | 20.1696 | +1.7186 |
| 3 | 21.5953 | 19.7898 | +1.8055 |
| 4 | 11.5375 | 15.3294 | -3.7919 |
| 5 | 23.1071 | 23.0105 | +0.0966 |
| 6 | 16.8556 | 17.8922 | -1.0366 |
| 7 | 19.6518 | 19.3324 | +0.3194 |
| 8 | 15.1962 | 12.7482 | +2.4480 |
| 9 | 20.1546 | 21.8229 | -1.6683 |
| 平均 | 19.6337 | 18.8605 | +0.7732 |

### 5-shot

| Seed | Baseline | Without Zentropy | 差值 |
|---|---:|---:|---:|
| 0 | 27.5197 | 24.4584 | +3.0613 |
| 1 | 27.9080 | 26.3820 | +1.5260 |
| 2 | 28.8317 | 26.9912 | +1.8405 |
| 3 | 26.3373 | 29.8449 | -3.5076 |
| 4 | 26.1605 | 30.7869 | -4.6264 |
| 5 | 24.7549 | 26.9035 | -2.1486 |
| 6 | 35.3790 | 27.3722 | +8.0068 |
| 7 | 30.8059 | 29.1424 | +1.6635 |
| 8 | 28.0969 | 17.8418 | +10.2551 |
| 9 | 24.7616 | 29.4418 | -4.6802 |
| 平均 | 28.0556 | 26.9165 | +1.1391 |

### 10-shot

| Seed | Baseline | Without Zentropy | 差值 |
|---|---:|---:|---:|
| 0 | 27.2434 | 32.7299 | -5.4865 |
| 1 | 32.6107 | 30.2790 | +2.3317 |
| 2 | 28.7360 | 31.7932 | -3.0572 |
| 3 | 25.1505 | 28.3477 | -3.1972 |
| 4 | 31.6793 | 31.1490 | +0.5303 |
| 5 | 35.2808 | 34.0315 | +1.2493 |
| 6 | 32.5013 | 29.0403 | +3.4610 |
| 7 | 31.8679 | 27.2234 | +4.6445 |
| 8 | 31.8195 | 26.1565 | +5.6630 |
| 9 | 30.7729 | 32.6185 | -1.8456 |
| 平均 | 30.7662 | 30.3369 | +0.4293 |

### 正式实验综合汇总

| Shot | Baseline mAP | Baseline 标准差 | Without Zentropy | 提升 | 提升 Seed 数 |
|---|---:|---:|---:|---:|---:|
| 1 | 14.0514 | 2.2264 | 13.5410 | +0.5104 | 6/10 |
| 2 | 19.6337 | 4.0884 | 18.8605 | +0.7732 | 7/10 |
| 5 | 28.0556 | 3.1693 | 26.9165 | +1.1391 | 6/10 |
| 10 | 30.7662 | 2.9443 | 30.3369 | +0.4293 | 6/10 |

### 原始结果存放位置

服务器项目根目录：

/home/qiuzl/lab_ztfd/

完整基线评估结果：

outputs/ztfd_{shot}shot_seed{seed}_seedfixed/zentropy_z5/eval/
MS-COCO_novel_{shot}shot_seed{seed}_summary.json

Without Zentropy 评估结果：

outputs/ztfd_{shot}shot_seed{seed}_seedfixed/without_zentropy/eval/
MS-COCO_novel_{shot}shot_seed{seed}_summary.json

以上均为自行复现的真实实验结果，与原论文报告的数据分开记录。
创新点实验必须尽量保持相同的数据划分、随机种子、训练配置
及评估协议。
## 2026-12-25 DCTPA 实验结束

完成 DCTPA V1、V2、属性文本增强、训练推理交叉评估、
文本敏感性及融合机制诊断。

未获得稳定检测精度提升，停止当前方案。
详细结果见 [创新点失败案例 003](./创新点失败案例.md)。

保留 feature/dctpa 分支及服务器实验结果，
不合并实验代码至 main。

下一阶段研究目标查询自适应的视觉多子原型匹配机制，
优先检查基线视觉子原型的实际多样性。

## 2026-12-25 QAVPM V1 实验结束（Step 24–25.4）

### 已完成实验

- Step 24：原始视觉子原型多样性分析。
- Step 25.1：特征投影后的视觉子原型多样性分析，共 12 组。
- Step 25.2：QAVPM 分类诊断脚本冒烟测试。
- Step 25.3：1/2/5/10-shot Seed 0 固定权重分类诊断。
- Step 25.4：5/10-shot Seed 1、2 稳定性验证。

### 实验结果

- 1-shot 子原型完全相同，QAVPM 残差为 0。
- 2/5/10-shot 子原型投影后仍具有明显多样性。
- 视觉子原型直接匹配的分类能力明显弱于基线融合类别原型。
- 5-shot 三 Seed 平均 Top1 提升：
  - IoU≥0.50：+0.072 个百分点。
  - IoU≥0.75：+0.053 个百分点。
- 10-shot 三 Seed 平均 Top1 提升：
  - IoU≥0.50：+0.137 个百分点。
  - IoU≥0.75：+0.190 个百分点。
- 5/10-shot 均有一个 Seed 出现性能下降。
- 整体分类收益微弱且不稳定。

### 实验决定

停止 QAVPM V1，不继续正式训练、超参数搜索或完整 mAP 评估。

上述结果为固定权重分类诊断结果，不是正式目标检测 mAP。

- 实验分支：`feature/qavpm`
- GitHub 诊断脚本提交：`1668f1e`
- 诊断脚本：`scripts/analyze_qavpm_step25.py`
- 服务器结果目录：
  `outputs/innovations/qavpm/step25_20261225_192005/`
- 保留全部实验结果及实验分支，不合并实验代码至 main。

详细实验记录见 [创新点失败案例 004](./创新点失败案例.md)。

## 2026-12-30 DLQC V1 阶段收尾（Step 26–26.21）

DLQC V1 使用同一个 Query 在最后三个解码层的预测框，计算最终框与前两层框的平均 IoU。以固定温度 0.05 在阈值筛选、同类 NMS 和 Top-100 之前调整检测分数。方法键为 `dlqc_last3_exp`，使用冻结的基线权重。

### 正式实验结果

在 MS-COCO novel 20 类的 4031 张验证图上，1、2、5、10-shot 各跑 Seed 0–9，共 40 组配对实验。

| Shot | Baseline mAP | DLQC V1 mAP | 提升（百分点） | 胜基线 |
|---|---:|---:|---:|---:|
| 1-shot | 14.0517 | 14.3152 | +0.2635 | 10/10 |
| 2-shot | 19.6337 | 19.9619 | +0.3282 | 10/10 |
| 5-shot | 28.0556 | 29.0161 | +0.9605 | 10/10 |
| 10-shot | 30.7662 | 32.0993 | +1.3330 | 9/10 |

40 组平均提升 0.7213 个 mAP 点，39 组超过基线，38 组超过 Objectness 对照。10-shot Seed 5 下降 0.0742 个点。排除两组最高增益后，其余 38 组平均仍提升约 0.4366 个点。

### 消融与开销

在 5-shot、3 个 Seed、800 张图的分阶段消融中，重新打分、重选 Top-100、调整同类 NMS 的顺序分别增加约 0.1972、0.1606、0.0770 个 mAP 点。该分解适用于本次子集和消融顺序。V1 新增可学习参数为 0，本次测速的平均推理耗时增加 0.835%。

### 复现与阶段决定

- 实验分支 `feature/dlqc`，已核对的复现提交 `422c724058`，评估入口 `scripts/analyze_dlqc_step26.py`。
- 正式结果目录 `outputs/innovations/dlqc/step26_full_20261229_124447/`。
- 完整归档为 `DLQC_V1_Step26.21_实验归档.md`，含复现命令、结果索引、对照及异常记录。
- 冻结当前 V1 配置，保留为论文创新点一的候选方法。自适应温度等变体结束当前调参。定稿前继续界定与 CQTR 等相关工作的区别。

## 2026-12-30 PCQS 实验结束（Step 27.2–27.8）

完成无效初始参考框诊断、替换预算、几何与语义对照，以及真实目标匹配。Step 27.2 初次诊断因原始 Top-900 含非有限参考框触发断言，后续保留原始选择作为对照，单独评估过滤与替换。

Seed 0 的 1-shot、5-shot 在 200 张图上分别仅取得 +0.0025、+0.0055 个 mAP 点。停止当前版本，保留 `feature/pcqs` 和服务器输出。配置、对照与日志路径见 [失败案例 005](./创新点失败案例.md#005--pcqs-原型语义与空间覆盖互补查询选择)。

## 2026-12-31 OSVA 数据检查（Step 28.0–28.1）

完成 1-shot 和 5-shot Seed 0–2 的目标尺度统计与约 1.25 倍安全裁剪检查。六组中所有含小目标的图片均存在可保留已有有效标注框的裁剪窗口。结果目录为 `outputs/innovations/osva/step28_1_20261231_101134/`。

正式微调待开展。后续从 `main` 建立 `feature/osva`，先做 1-shot Seed 0 的原始基线、同预算随机安全裁剪、OSVA 定向裁剪配对实验。
## 2026-12-31 OSVA 实验收尾（Step 28.2–28.4）

完成 1-shot Seed 0 的原图、同预算随机安全裁剪、OSVA 定向裁剪三组训练与完整验证。mAP 分别为 12.0981、9.3572、6.6880。OSVA 相对同轮原图基线下降 5.4101 个点，相对随机裁剪下降 2.6692 个点。

历史权重统一复评为 9.6830，与原评估一致。本轮原图基线与历史权重的差异另行保留。停止扩大当前裁剪配置，保留 `feature/osva` 与服务器日志、权重和预测。实验口径与结果路径见 [失败案例 006](./创新点失败案例.md#006--osva-目标尺度与标注一致性双流视图增强)。

## 2026-12-31 NSPV V1 + DLQC 正式实验归档

NSPV V1 复用基线冻结 DINOv2 ViT-B/14 与 Z-Entropy 视觉原型，在原生 768 维特征空间对 DINO 预测框做 7×7 RoIAlign 语义匹配，与基线条件类别分布对称融合（$\alpha=0.5$），并结合基于 Bhattacharyya 系数的跨空间一致性分离（$\gamma=0.5$）与多标签 Top-K 解码，与 DLQC V1（温度 0.05）联合。全流程新增可学习参数为 0，不重新训练，严格单图推理。

### 正式实验结果

在 MS-COCO novel 20 类的 4031 张验证图上，1、2、5、10-shot 各跑 Seed 0–9，共 40 组配对实验（`baseline` 与 `dlqc` 均与历史正式归档一致）：

| Shot | Baseline mAP | DLQC 单独 | NSPV 单独 | NSPV + DLQC | 联合提升（百分点） | 胜基线 / 胜 DLQC |
|---|---:|---:|---:|---:|---:|---:|
| 1-shot | 14.052 | 14.315 (+0.263) | 17.095 (+3.043) | **19.411** | **+5.359** | 10/10 / 10/10 |
| 2-shot | 19.634 | 19.962 (+0.328) | 23.040 (+3.406) | **25.389** | **+5.755** | 10/10 / 10/10 |
| 5-shot | 28.056 | 29.016 (+0.960) | 30.782 (+2.726) | **33.117** | **+5.062** | 10/10 / 10/10 |
| 10-shot | 30.766 | 32.099 (+1.333) | 34.027 (+3.261) | **36.179** | **+5.413** | 10/10 / 10/10 |

40 组均值从 23.127 提升至 28.524（**+5.397** 个 mAP 点，**40/40 全胜基线与 DLQC**，单组最小提升 +1.46，最大 +11.87）。DLQC 单独 +0.721、NSPV 单独 +3.109，两者联合超出线性叠加 +1.567 个点；2/5/10-shot 跨 Seed 标准差分别降低 28%、45%、52%。FP32 下 40 组平均 DINO 耗时 62.99 ms/图，DINOv2+RoIAlign 耗时 50.48 ms/图（+80.1%）。

### 复现与阶段决定

- 实验分支 `feature/nspv`，核对提交 `2028e7d964`，评估入口 `scripts/eval_nspv.py`。
- 正式结果目录 `outputs/innovations/nspv/v1_full_40runs_20261231_171407/`。
- 完整归档见 `feature/nspv` 分支的 `NSPV_V1_实验归档.md`。
- 冻结 NSPV V1 配置，作为论文创新点二与创新点一 DLQC 构成联合方案；保留实验分支，不把实验代码合并至 `main`。