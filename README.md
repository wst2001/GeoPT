# GeoPT 代理模型与点云特征提取模块说明

本仓库基于 **GeoPT（Geometry-Dynamics Lifted Pre-Training，基于 8 层 Transolver 骨干网络）**，面向物理仿真代理模型建模提供两项核心能力与调用接口：

1. **逐点几何特征提取（`extract_features.py` / `geopt_feature/`）**：使用预训练编码器，将任意点数三维点云（可选掩码、法线、SDF）映射为逐点 256 维高维特征，供下游代理模型或预测头直接使用。
2. **下游物理场代理模型微调与评估（`run.py` / `scripts/finetune/`）**：加载 GeoPT 预训练权重，在下游三维网格/点云仿真数据集上进行微调训练与测试评估（支持全网格测试及整云平均特征导出）。

---

## 目录结构

```text
GeoPT/
├── extract_features.py          # 特征提取 CLI 入口
├── geopt_feature/               # 特征提取 Python API 包（ExtractConfig / GeoPTFeatureExtractor）
├── run.py                       # 下游微调与评估 CLI 入口
├── exp/
│   ├── GeoPT_finetune.py        # GeoPT 微调与评估主流程
│   ├── steady_cond.py           # 条件稳态基线流程（from-scratch 对照）
│   └── dynamics_config.py       # 各物理任务的动力学 prompt 生成函数
├── models/                      # Transolver 骨干与模型工厂
├── layers/                      # Physics Attention 层（支持变长点云 mask）
├── data_provider/               # 下游基准数据加载器
├── data_preprocess/             # 下游原始数据预处理脚本（如 AirCraft_process.py）
├── scripts/
│   ├── finetune/                # GeoPT 微调启动脚本（craft / crash / dtchull / drivAerml / nasa）
│   └── from_scratch_GeoPT_cond/ # 不加载预训练权重的对照脚本
├── checkpoints/                 # 预训练权重与下游微调权重（核心：GeoPT_8layers.pt）
├── tests/                       # 单元测试
└── requirements.txt             # 完整依赖清单
```

---

## 1. 环境安装与权重准备

推荐使用 **Python 3.10**。

### 1.1 安装依赖

- **仅使用点云特征提取（最小依赖）**：

```bash
pip install torch numpy scipy einops
```

> 说明：`timm` 非必需，`models/Transolver.py` 会在缺少 `timm` 时自动回退到 `torch.nn.init.trunc_normal_`；`scipy` 用于缺失法线时的 kNN-PCA 法线估计。

- **完整环境（含微调训练、预处理与可视化）**：

```bash
pip install -r requirements.txt
```

### 1.2 预训练与下游权重

权重统一位于 `checkpoints/` 目录：

| 文件名 | 说明 |
| --- | --- |
| `checkpoints/GeoPT_8layers.pt` | **核心预训练权重**（约 15 MB，169 个张量），用于特征提取和所有下游微调 |
| `checkpoints/aircraft_geopt_pretrained_transolver8.pt` | AirCraft 下游微调权重（坐标归一化修复后 `affine_v2` 版，`out_dim=6`） |
| `checkpoints/carcrash_geopt_pretrained_transolver8.pt` | CarCrash 下游微调权重（`out_dim=1`） |
| `checkpoints/dtchull_geopt_pretrained_transolver8.pt` | DTCHull 下游微调权重（`out_dim=4`） |

特征提取加载 `GeoPT_8layers.pt` 时会执行**严格权重校验**（169 个张量全部匹配），缺失或不匹配会直接报错。若需重新获取官方权重，可前往 [HuggingFace - GeoPT](https://huggingface.co/GeoPT)。

---

## 2. 快速自检（10 秒验证环境与接口）

在 `GeoPT/` 目录下执行以下命令，不依赖任何外部数据集即可验证 Python API 与 CLI 接口是否正常：

```bash
# 1. 验证 Python API（CPU 即可运行，有 GPU 可将 device 改为 'cuda'）
python -c "
import numpy as np
from geopt_feature import ExtractConfig, GeoPTFeatureExtractor

pts = np.random.randn(64, 3).astype(np.float32)
mask = np.zeros(64, dtype=np.int64); mask[:20] = 1
ext = GeoPTFeatureExtractor(ExtractConfig(device='cpu'))
feat, prep = ext.extract(pts, mask)
print('OK:', feat.shape, feat.dtype, prep.point_index.shape)
"

# 2. 运行内置单元测试
python -m unittest discover -s tests
```

看到 `OK: (20, 256) float32 (20,)` 与单元测试 `OK` 即说明基础环境与模块接口工作正常。

---

## 3. 接口一：GeoPT 逐点特征提取

将**三维点云坐标 + 可选 0/1 掩码**转换成**掩码为 1 的每个点的 256 维上下文特征**（取自最后一个 Transolver block 在输出头 `mlp2` 之前的逐点隐藏表示），支持任意可变点数（实测 `N` 从 37 到 100,000+）。

### 3.1 输入格式（CLI）

每个样本一个 `.npz` 文件，可传单个 `.npz` 路径或包含多个 `.npz` 的目录（不同样本点数 `N` 可以不同）：

| 数组键名 | 形状 | 类型 | 是否必需 | 说明 |
| --- | --- | --- | --- | --- |
| `points` | `(N, 3)` | float | **必需** | 点云三维坐标 |
| `mask` | `(N,)` | 0/1 或 bool | 可选 | 需要导出特征的点，缺省视为全 1 |
| `normals` | `(N, 3)` | float | 可选 | 表面法线，提供时优先于 `--normal-source` |
| `sdf` | `(N,)` | float | 可选 | 有向距离，提供时优先于 `--sdf-value` |

构造示例：

```python
import numpy as np
np.savez("my_clouds/sample_0.npz", points=points, mask=mask)
```

> **14 通道说明**：预训练编码器固定接收 14 通道输入（坐标 3 + 坐标 3 + SDF 1 + 法线 3 + 动力学方向 3 + 动力学幅值 1）。输入中缺失的法线默认由局部 kNN-PCA 自动估计（朝远离质心方向定向），动力学 prompt 由 `--dynamics-direction` 与 `--dynamics-magnitude` 合成。若任务有明确的来流或撞击方向，请显式传入，这些配置会直接影响特征数值。

### 3.2 坐标系与掩码约定

- **坐标系归一化**：GeoPT 在归一化几何域中预训练，默认约定 **轴 0 = 长度方向（缩放到跨度 5.0 且均值归零）、轴 1 = 竖直方向（最小值归零）**。
  - 若原始点云是 **Z 轴朝上**，请加 `--axis-order xzy`（Python API 中传 `axis_order='xzy'`）。
  - 若坐标已完成 GeoPT 域归一化，请加 `--no-normalize-geometry`（Python API 中传 `normalize_geometry=False`）。
- **掩码语义**：
  - 默认 `mask == 0` 的点被视为**无效点**，在归一化、法线估计和编码前即剔除；变长批处理时自动右补齐并在 Physics Attention 中屏蔽，数值等价于逐样本物理删除无效点。
  - 若 `mask == 0` 的点属于有效背景几何（例如完整场景中仅导出某个部件的特征），请加 `--encode-all-points`，此时所有点均参与编码，但仍只导出 `mask == 1` 的点的特征。

### 3.3 CLI 调用方式与参数

```bash
# 基础用法（目录或单个 .npz 文件均可）
python extract_features.py \
  --input ./my_clouds \
  --output ./results/geopt_features

# Z 轴朝上、指定动力学方向与批大小
python extract_features.py \
  --input ./my_clouds \
  --output ./results/geopt_features \
  --axis-order xzy \
  --dynamics-direction 0,0,1 \
  --dynamics-magnitude 0.3 \
  --batch-size 4 \
  --gpu 0
```

完整参数表：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--input` | 必填 | 输入 `.npz` 文件路径，或包含 `.npz` 的目录 |
| `--output` | 必填 | 输出目录（自动创建） |
| `--checkpoint` | `checkpoints/GeoPT_8layers.pt` | 预训练权重路径（相对 `GeoPT/` 根目录或绝对路径） |
| `--gpu` | `0` | `CUDA_VISIBLE_DEVICES` 设备号 |
| `--device` | `cuda` | 计算设备：`cuda` / `cpu`（无 CUDA 时自动回退 CPU） |
| `--dtype` | `float32` | 推理精度：`float32` / `float16` |
| `--batch-size` | `1` | 前向批大小，变长样本自动补齐并屏蔽 |
| `--no-normalize-geometry` | 关 | 关闭几何归一化，直接使用原始坐标 |
| `--axis-order` | `xyz` | 归一化前的轴置换，Z 朝上用 `xzy` |
| `--target-length` | `5.0` | 归一化后轴 0 的跨度 |
| `--normal-source` | `estimate` | 缺失法线时的策略：`estimate`（kNN-PCA）/ `zeros` |
| `--normal-neighbors` | `16` | 法线估计 kNN 邻居数 |
| `--sdf-value` | `0.0` | 缺失 SDF 时的填充值（表面点用 `0.0`） |
| `--dynamics-direction` | `1,0,0` | 动力学 prompt 方向向量（逗号分隔 3 个浮点数） |
| `--dynamics-magnitude` | `0.3` | 动力学 prompt 幅值标量 |
| `--encode-all-points` | 关 | 让 `mask == 0` 的点参与几何编码（导出仍只保留 `mask == 1`） |
| `--overwrite` | 关 | 覆盖重算已存在的输出文件；未开启时跳过已有样本并保留 `manifest.json` 记录 |

### 3.4 输出格式（CLI）

在 `--output` 目录下，为每个输入样本生成 `<样本名>_features.npz`，并统一写入一份 `manifest.json`（记录本次提取的完整配置、特征维度与各样本点数）：

| 数组键名 | 形状 | 类型 | 说明 |
| --- | --- | --- | --- |
| `features` | `(M, 256)` | float32 | 逐点特征，`M = mask.sum()`，行序与 `point_index` 升序一致 |
| `point_index` | `(M,)` | int64 | 每行特征对应**输入** `points` 中的原始行号 |
| `points` | `(M, 3)` | float32 | 导出点的**原始**坐标（未归一化） |
| `geometry_scale` | 标量 | float64 | 几何归一化缩放系数 |
| `geometry_offset` | `(3,)` | float64 | 几何归一化平移向量 |

还原为与原始输入等长的稠密特征示例：

```python
import numpy as np

with np.load("results/geopt_features/sample_0_features.npz") as d:
    feat, idx = d["features"], d["point_index"]

dense = np.zeros((N, 256), dtype=np.float32)
dense[idx] = feat
```

### 3.5 Python API 调用方式

可在任意工作目录调用（只要将 `GeoPT/` 加入 `sys.path` 即可，`GeoPTFeatureExtractor` 会自动定位自身根目录下的 `models/` 与默认权重）：

```python
import sys
sys.path.insert(0, "/path/to/GeoPT")

from geopt_feature import ExtractConfig, GeoPTFeatureExtractor

cfg = ExtractConfig(
    checkpoint="checkpoints/GeoPT_8layers.pt",
    axis_order="xzy",               # Z 朝上数据；若已是 Y 朝上保持 'xyz'
    dynamics_direction=(1.0, 0.0, 0.0),
    dynamics_magnitude=0.3,
    device="cuda",
)
extractor = GeoPTFeatureExtractor(cfg)

# 单样本提取：返回 features (M, 256) 与 prepared (含 point_index / scale / offset)
features, prepared = extractor.extract(
    points,           # (N, 3) np.ndarray
    mask=mask,        # 可选 (N,)
    normals=None,     # 可选 (N, 3)
    sdf=None,         # 可选 (N,)
)
```

批量变长提取可配合 `prepare_sample` 与 `extractor.encode_prepared(samples)` 使用，详见 `geopt_feature/extractor.py`。

---

## 4. 接口二：GeoPT 代理模型微调与评估

通过 `run.py` 在下游物理仿真数据集上加载 `GeoPT_8layers.pt` 预训练参数（自动过滤输出头 `mlp2` 与 `ln_3`），微调端到端物理场预测模型，并自动在采样点集与全网格（full mesh）上完成评估。

### 4.1 一键启动脚本

仓库在 `scripts/finetune/` 下提供了 5 个任务的现成微调脚本（在 `GeoPT/` 根目录执行）：

| 脚本 | 物理任务 | `--loader` | `--dynamics` | `--out_dim` | `--normalize` | 默认数据目录 |
| --- | --- | --- | --- | ---: | ---: | --- |
| `scripts/finetune/GeoPT_craft.sh` | 飞机气动 | `AirCraft` | `craft` | `6` | `1` | `./aircraft_npys_affine_v2` |
| `scripts/finetune/GeoPT_crash.sh` | 汽车碰撞 | `Car_Crash` | `crash` | `1` | `1` | `./car_crash_npys` |
| `scripts/finetune/GeoPT_dtchull.sh` | 船体水动力 | `DTCHull` | `hull` | `4` | `1` | `./dtchull_npys` |
| `scripts/finetune/GeoPT_drivAerml.sh` | 汽车气动 | `DrivAerML` | `drivAerml` | `4` | `1` | `./drivAerml_npys` |
| `scripts/finetune/GeoPT_nasa.sh` | NASA 气动 | `NASA` | `nasa` | `1` | `0` | `./nasa_npys` |

示例：

```bash
# 运行 AirCraft 微调与测试
bash ./scripts/finetune/GeoPT_craft.sh

# 运行不加载预训练权重的对照实验（from scratch）
bash ./scripts/from_scratch_GeoPT_cond/Transolver_craft.sh
```

### 4.2 `run.py` 核心命令与参数说明

**微调训练 + 测试（`--eval 0`）**：

```bash
python run.py \
  --gpu 0 \
  --data_path ./aircraft_npys_affine_v2 \
  --loader AirCraft \
  --task GeoPT_finetune \
  --dynamics craft \
  --geotype unstructured \
  --space_dim 3 \
  --fun_dim 11 \
  --out_dim 6 \
  --normalize 1 \
  --model Transolver \
  --n_hidden 256 \
  --n_heads 8 \
  --n_layers 8 \
  --mlp_ratio 2 \
  --slice_num 32 \
  --ntrain 100 \
  --ntest 50 \
  --batch-size 1 \
  --epochs 200 \
  --seed 20260919 \
  --eval 0 \
  --finetune 1 \
  --finetune_name GeoPT_8layers \
  --save_name craft_geopt_8layers
```

**仅加载已有下游权重进行评估（`--eval 1`）**：

将上述命令中的 `--eval 0` 改为 `--eval 1`，并将 `--save_name` 指向 `./checkpoints/<save_name>.pt`（例如 `--save_name aircraft_geopt_pretrained_transolver8`）。若同时设置 `--extract_feature 1`，测试阶段会在输出目录额外导出整云平均特征 `mean_features.npy` 与 `mean_features_full.npy`。

关键参数说明：

| 参数类别 | 参数 | 说明 |
| --- | --- | --- |
| 任务与模式 | `--task` | 默认 `GeoPT_finetune`（使用 `dynamics_config.py` 合成动力学 prompt）；也支持 `steady_cond` |
| | `--eval` | `0` = 训练 + 采样测试 + 全网格测试；`1` = 直接加载 `./checkpoints/<save_name>.pt` 进行测试 |
| | `--finetune` / `--finetune_name` | `--finetune 1` 时加载 `./checkpoints/<finetune_name>.pt`（默认用 `GeoPT_8layers`） |
| 数据配置 | `--data_path` | 预处理后的 `.npy` 数据目录 |
| | `--loader` | 数据集加载器：`AirCraft` / `Car_Crash` / `DTCHull` / `DrivAerML` / `NASA` |
| | `--dynamics` | 动力学 prompt 类型：`craft` / `crash` / `hull` / `drivAerML` / `nasa`（定义见 `exp/dynamics_config.py`） |
| | `--ntrain` / `--ntest` | 训练集与测试集样本数 |
| | `--normalize` / `--norm_type` | 是否对输出场归一化（支持 `0/1` 或 `true/false`）；`UnitTransformer` 或 `UnitGaussianNormalizer` |
| 模型结构 | `--space_dim` / `--fun_dim` / `--out_dim` | 加载 `GeoPT_8layers` 时必须保持 `space_dim=3, fun_dim=11, n_hidden=256, n_heads=8, n_layers=8, mlp_ratio=2, slice_num=32`，仅 `--out_dim` 随下游物理场通道数调整 |
| 训练超参 | `--epochs` / `--batch-size` / `--lr` / `--optimizer` / `--scheduler` | 默认 `AdamW` + `OneCycleLR`，`lr=1e-3`，`seed=0` |
| 输出与调试 | `--save_name` | 本次实验标识，决定权重、日志与结果文件名 |
| | `--gpu` / `--vis_num` / `--extract_feature` | 指定 GPU 编号、可视化样本数、是否在测试时导出整云平均特征 |

### 4.3 数据格式与输出产物

- **输入数据（以 `AirCraft` 为例）**：由 `data_preprocess/` 下脚本预处理生成的目录，每个样本包含：
  - `x_<i>.npy`：`(N, 7)`，依次为归一化后的 `[x, y, z, sdf, nx, ny, nz]`
  - `y_<i>.npy`：`(N, out_dim)`，目标物理场真值
  - `cond_<i>.npy`：工况条件向量（如 `AirCraft` 为 `[mach, aoa, beta]`，`DTCHull` / `Car_Crash` 为角度，`NASA` 为 `[mach, aoa]`）
- **输出产物**（均以运行目录 `GeoPT/` 为基准）：
  - 模型权重：`./checkpoints/<save_name>.pt`（每 100 epoch 及训练结束保存）
  - 损失曲线：`./training_logs/<save_name>_train_loss.npy`、`./training_logs/<save_name>_test_loss.npy`（每 10 epoch 及结束保存）
  - 评估结果与可视化：`./results/<save_name>/`（标准输出打印采样测试与全网格测试的 `rel_err`、`mse`、`mae`；若开启 `--extract_feature 1`，额外生成 `mean_features.npy` 与 `mean_features_full.npy`）

---

## 5. 对接注意事项

1. **运行目录**：`run.py` 内部使用相对路径读写 `./checkpoints/`、`./training_logs/` 与 `./results/`，调用 `run.py` 时请将工作目录设为 `GeoPT/`。`extract_features.py` 与 `geopt_feature` Python API 无工作目录限制。
2. **GPU 需求**：特征提取支持 `cuda` 与 `cpu`；`run.py` 微调与评估当前需要 CUDA GPU。
3. **几何域对齐**：GeoPT 预训练效果强依赖坐标系与归一化尺度一致。在准备自定义三维几何时，务必确认朝向（Y 朝上 vs Z 朝上）并保持长度轴跨度归一化到 `5.0`（详见 `data_preprocess/AirCraft_process.py` 与 `geopt_feature/preprocess.py`）。

---

## 参考与致谢

- 论文：*GeoPT: Scaling Physics Simulation via Lifted Geometric Pre-Training*（ICML 2026，[arXiv:2602.20399](https://arxiv.org/abs/2602.20399)）
- 官方项目主页：<https://physics-scaling.github.io/GeoPT/>
- 骨干实现参考：[Transolver](https://github.com/thuml/Transolver)、[Neural-Solver-Library](https://github.com/thuml/Neural-Solver-Library)
