# GLSP 首轮验证

实验分支为 `feature/glsp`，起点为 `4637f2d`。目标是缓解 1-shot 下同类子原型完全重复的问题。当前只验证代码和模拟特征，真实 COCO 精度待测。

## 方法

1. 沿用 `zentropy_z5` 的全局实例向量和 Sinkhorn 方法。每类保留 15 个子原型，索引 0 的向量原样保留。1-shot 时它就是原来的归一化实例向量。
2. 在原型构建阶段读取框内 DINOv2 特征和有效掩码。按每个实例自己的有效范围分为 4×4 网格。忽略填充和空格，对每格求均值，应用与全局池化相同的通道权重，再归一化。只有一个有效 patch 的实例不提供局部候选。
3. 按类别汇总局部向量。对其余每个全局子原型 g，计算候选 l 与 g 的非负余弦相似度 c。令 m 为该候选与保留的首个全局向量及已选局部向量的最大余弦相似度。选取 c × max(0, 1 − m) 最大的候选，避免反复使用相同局部信息。
4. 令 K 为本类实际支持实例数，融合系数 a = 0.5 × c / √K。新向量为归一化后的 (1 − a)g + a·l。候选不足两个或当前最佳得分不超过 1e-6 时保留原向量。按原有子原型权重重新汇总受影响的类别。
5. 4×4 和 0.5 是首版待验证的超参数。局部细节来自已有标注，不能代表新的观察视角。目标很小时允许子原型重复。判断效果需比较相同 shot、相同 seed 的检测指标。

检测器接口、文本引导融合、损失函数和微调过程保持原样。启用入口为 `scripts/run_ztfd_ablation.py --variants glsp`。只在该分支单独选择此变体时运行，默认沿用现有按种子划分的标注。常规实验入口和默认变体集合不自动加入 GLSP。

## 云端 Linux SSH VSCode

在现有仓库运行，使用已安装的 ztfd 环境。先检查工作区。如有本地修改或分支不符，先核对，避免强制切换。以下示例均为 1-shot、Seed 0。

```bash
cd /home/qiuzl/lab_ztfd
git status --short --branch
git fetch origin
git switch feature/glsp
git log -1 --oneline
conda activate ztfd
python -m unittest discover -s tests -p test_glsp.py -v
python scripts/run_ztfd_ablation.py --variants glsp --shot 1 --seed 0 --dry-run
```

预期 6 项测试全部通过，特别留意 PyTorch 集成测试是否被跳过。预演仅打印命令并建立目录，不运行训练。默认写入 `outputs/innovations/1shot_seed0/glsp/`。不要将基线目录指定为输出目录。

### 先只构建原型

核实 GPU、磁盘、权重及标注。以下命令不会训练或评估。首次执行建议检查输出目录中无需要保留的同名 GLSP 文件。

```bash
nvidia-smi
df -h .
ls MS-COCO/annotations/novel_1_shot_seed0.json weights/dinov2_vitb14.pth openclip/vit_base_patch16_clip_224.openai/open_clip_pytorch_model.bin
python scripts/run_ztfd_ablation.py --variants glsp --shot 1 --seed 0 --skip-train --skip-eval
```

运行下列检查，查看实际发生变化的类别。部分小目标类别回退是允许的。如果所有类别都回退，应先检查特征与掩码。

```bash
python - <<'PY'
import torch
from pathlib import Path
p = Path("outputs/innovations/1shot_seed0/glsp")
prefix = "MS-COCO_novel_1shot_seed0"
v = torch.load(p / "visual_prototypes" / f"{prefix}_visual_prototypes.pt", map_location="cpu", weights_only=True)
t = torch.load(p / "text_prototypes" / f"{prefix}_text_prototypes.pt", map_location="cpu", weights_only=True)
x = v["role_subprototypes"]
assert v["subprototype_type"] == "glsp" and x.shape == (20, 15, 768)
assert torch.equal(v["class_ids"], t["class_ids"])
assert torch.isfinite(x).all() and torch.isfinite(v["prototypes"]).all()
assert all(c["shots"] == 1 for c in v["glsp"]["classes"])
print(v["glsp"])
print("出现不同子原型的类别数", ((x - x[:, :1]).abs().amax(dim=(1, 2)) > 1e-6).sum().item())
PY
```

### 可选的小规模训练检查

仅在前面检查通过后执行。用单独的 smoke 目录，1 轮、最多 2 次迭代，评估最多 10 张图。这个输出不能用于论文对比。

```bash
python scripts/run_ztfd_ablation.py --variants glsp --shot 1 --seed 0 --epochs 1 --max-iters 2 --max-images 10 --output-root outputs/innovations/smoke_1shot_seed0
```

后续正式实验需先核对历史日志。使用同一初始化权重、数据划分、种子、训练配置和完整验证集。首组正式实验可在确认原型配置一致后沿用已构建的原型，使用 `--skip-prototypes`。不要复用 smoke 权重或评估结果。正式结果应保留命令、提交号、日志和评估文件，再按 seed 配对比较 mAP、AP50、AP75 及小目标 AP。
