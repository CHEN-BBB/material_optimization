# 代码结构详细文档

## 1. config.py — 全局配置

定义所有全局常量，其他模块通过 `from config import ...` 引用。

### 路径配置
| 变量 | 值 | 说明 |
|------|-----|------|
| `PROJECT_ROOT` | `Path(__file__).parent` | 项目根目录 |
| `DATA_DIR` | `PROJECT_ROOT / "data"` | 数据目录 |
| `OUTPUT_DIR` | `PROJECT_ROOT / "output"` | 输出目录 |
| `MODEL_DIR` | `OUTPUT_DIR / "models"` | 模型权重目录 |
| `VIS_DIR` | `OUTPUT_DIR / "visualization"` | 可视化输出目录 |

### RVE参数
| 变量 | 值 | 说明 |
|------|-----|------|
| `RVE_SIZE` | 20.0 | RVE立方体边长（mm） |
| `GRID_N` | 3 | 顶点网格维度（3×3×3） |
| `N_VERTICES` | 27 | 顶点总数 |
| `N_ELEMENTS` | 158 | 可能的元素总数（运行时计算） |
| `TRUSS_DIAMETER` | 1.5 | 桁架直径（mm） |
| `VERTEX_SPACING` | 10.0 | 相邻顶点间距（mm） |

### 材料参数（PLA）
| 变量 | 值 | 说明 |
|------|-----|------|
| `ELASTIC_MODULUS` | 1.42e3 | 弹性模量（MPa） |
| `POISSON_RATIO` | 0.3 | 泊松比 |
| `DENSITY` | 1.2e-6 | 密度（kg/mm³） |
| `TENSILE_STRENGTH` | 33.0 | 抗拉强度（MPa） |
| `COMPRESSIVE_STRENGTH` | 48.0 | 抗压强度（MPa） |

### 仿真参数
| 变量 | 值 | 说明 |
|------|-----|------|
| `COMPRESSION_SPEED` | 1.0 | 压缩速度（mm/s） |
| `MAX_DISPLACEMENT` | 10.0 | 最大位移（mm） |
| `N_SUBSTEPS` | 50 | 载荷子步数 |

### ML训练参数
| 变量 | 值 | 说明 |
|------|-----|------|
| `BATCH_SIZE` | 64 | 批大小 |
| `LEARNING_RATE` | 1e-3 | 学习率 |
| `N_EPOCHS` | 200 | 训练轮数 |
| `LATENT_DIM` | 64 | 隐空间维度 |
| `DEVICE` | "cuda"/"cpu" | 自动检测 |

---

## 2. data/ — 数据模块

### data/rve.py — RVE构建

**核心功能**：生成27顶点的3×3×3网格，枚举所有可能的元素（边）。

#### 关键函数

```python
def vertex_index(i, j, k) -> int
```
将网格坐标 (i,j,k) 转换为线性索引 0..26。
- i,j,k ∈ {0,1,2}
- 索引 = i×9 + j×3 + k

```python
def generate_vertices() -> np.ndarray  # shape: (27, 3)
```
生成27个顶点的3D坐标，缩放到RVE尺寸。
- 坐标范围：[0, 10, 20] mm（每个轴）

```python
def enumerate_elements() -> (list, dict)
```
枚举所有可能的元素（26邻接）。
- 条件：max(|Δi|,|Δj|,|Δk|) = 1
- 返回：元素列表 [(v1,v2), ...] 和 ID映射 {(v1,v2): 1-based_id}
- 总数：158条元素

**元素类型分布**：
| 长度 (mm) | 数量 | 类型 |
|-----------|------|------|
| 10.000 | 54 | 面相邻（沿轴） |
| 14.142 | 72 | 面对角线 |
| 17.321 | 32 | 体对角线 |

#### 全局变量（模块加载时计算）

| 变量 | 类型 | 说明 |
|------|------|------|
| `VERTICES` | (27,3) array | 顶点坐标 |
| `ELEMENTS` | list of (v1,v2) | 元素列表 |
| `N_ELEMENTS` | int | 元素总数 (158) |
| `ELEMENT_LENGTHS` | (158,) array | 各元素长度 |

---

### data/fingerprint.py — 指纹编码

**核心功能**：晶格构型 ↔ 二进制指纹向量的相互转换。

#### 编码格式

指纹向量长度 = N_ELEMENTS (158)，每个位置对应一条元素：
- `1` = 该元素存在
- `0` = 该元素不存在

#### 关键函数

```python
def encode_fingerprint(active_elements: set) -> np.ndarray
```
元素ID集合 (1-based) → 二进制向量 (158,)

```python
def decode_fingerprint(fingerprint, threshold=0.5) -> set
```
二进制向量 → 元素ID集合 (1-based)

```python
def random_fingerprint(n_elements_range=(5, 50)) -> np.ndarray
```
生成随机指纹，元素数量在指定范围内均匀采样。

```python
def random_fingerprint_biased(n_elements_range=(5, 50)) -> np.ndarray
```
生成有偏随机指纹：从种子元素开始，优先添加相邻元素，产生更合理的结构。

```python
def is_valid_structure(fingerprint, threshold=0.5) -> bool
```
验证结构有效性：
1. 至少有一条活动元素
2. 每条元素至少一端与其他元素共享顶点
3. 所有元素构成单一连通分量（BFS检查）

---

### data/dataset.py — 数据集管理

#### 关键函数

```python
def generate_dataset(n_samples, min_elements, max_elements, ...) -> pd.DataFrame
```
生成数据集：
1. 对每个样本，50%概率用有偏随机，50%纯随机生成指纹
2. 运行FEA仿真获取质量和抗压强度
3. 保存为CSV

CSV格式：
```
elem_1, elem_2, ..., elem_158, mass, compressive_strength
0, 1, ..., 0, 0.00123, 25.67
```

```python
def load_dataset(path) -> pd.DataFrame
def split_dataset(df, train_ratio=0.7, val_ratio=0.15) -> (train, val, test)
def get_features_targets(df) -> (X, y)
```

---

## 3. simulation/ — 仿真模块

### simulation/material.py — PLA材料模型

#### PLAMaterial类

```python
class PLAMaterial:
    E = 1.42e3       # MPa
    nu = 0.3
    rho = 1.2e-6     # kg/mm³
    sigma_t = 33.0   # MPa
    sigma_c = 48.0   # MPa
```

**关键方法**：

```python
def stress_strain(strain) -> stress
```
线弹性 + 脆性断裂模型：
- 应力 = E × 应变（线弹性段）
- |应力| > σ_c 时应力归零（脆性断裂）

```python
def element_stiffness_matrix(diameter, length, direction) -> K (6×6)
```
3D桁架单元刚度矩阵：
- 6自由度（2节点 × 3方向）
- 仅轴向刚度：K = EA/L × T^T × T

```python
def element_mass(diameter, length) -> mass (kg)
```
单元质量 = 截面积 × 长度 × 密度

---

### simulation/fea.py — 有限元求解器

#### PythonTrussFEA类（Python求解器）

**求解流程**：

1. **组装刚度矩阵** `assemble_stiffness(active_elements)`
   - 遍历所有活动元素
   - 计算局部刚度矩阵（6×6）
   - 组装到全局矩阵 (81×81)

2. **定义边界条件** `get_boundary_conditions()`
   - 底面 (z=0)：固定所有自由度
   - 顶面 (z=20)：施加z方向位移

3. **增量求解** `run_compression(active_elements)`
   - 将总位移分为N个子步
   - 每步求解 K·du = f
   - 正则化：K_reg = K + 1e-10·I（防止奇异）
   - 计算单元应力：σ = E × (u2-u1)·d / L
   - 检查失效：|σ| ≥ 48 MPa → 坍塌

4. **输出**：
   ```python
   {
       'mass': float,              # 总质量 (kg)
       'compressive_strength': float,  # 最大应力 (MPa)
       'max_displacement': float,  # 坍塌位移 (mm)
       'force_displacement': list, # 力-位移曲线
       'collapsed': bool,          # 是否坍塌
       'collapse_step': int        # 坍塌步数
   }
   ```

#### PyMAPDLFEA类（ANSYS求解器）

使用 `ansys-mapdl-core` 包自动化ANSYS仿真：
- 单元类型：BEAM188
- 截面：圆形 CSOLID (r=0.75mm)
- 材料：PLA
- 大变形：NLGEOM ON
- 增量加载：1mm/s

---

### simulation/compression.py — 压缩测试接口

```python
def run_compression_test(fingerprint, use_ansys=False) -> dict
def batch_compression(fingerprints, use_ansys=False) -> (masses, strengths)
```

---

## 4. models/forward/ — 正向回归模型

### models/forward/mlp.py — 多层感知机

**架构**：
```
Input (158) → Linear(512) → BN → ReLU → Dropout(0.3)
           → Linear(256) → BN → ReLU → Dropout(0.3)
           → Linear(128) → BN → ReLU → Dropout(0.3)
           → Linear(2) → [mass, strength]
```

**训练**：
- 损失函数：MSE
- 优化器：Adam
- 学习率调度：ReduceLROnPlateau (patience=10, factor=0.5)

**接口**：
```python
trainer = MLPTrainer()
trainer.fit(X_train, y_train, X_val, y_val, n_epochs=200)
pred = trainer.predict(X_test)
metrics = trainer.get_metrics(X_test, y_test)  # {'mass': {r2, mae, rmse}, ...}
trainer.save() / trainer.load()
```

---

### models/forward/gpr.py — 高斯过程回归

**实现**：使用 scikit-learn 的 `GaussianProcessRegressor`。

**特点**：
- 对质量(mass)和抗压强度分别训练独立的GPR模型
- 核函数：ConstantKernel × RBF + WhiteKernel
- 标准化输入特征
- 支持不确定性估计

**接口**：
```python
gpr = GPRForwardModel()
gpr.fit(X_train, y_train)
pred, uncertainty = gpr.predict_with_uncertainty(X_test)
```

---

### models/forward/gnn.py — 图神经网络

**图表示**：
- 节点：27个顶点，特征 = 3D坐标 (x,y,z)
- 边：活动元素（双向）
- 全局读取：预测质量 + 强度

**架构**：
```
Node features (27, 3)
  → GCNConv(3, 64) + BN + ReLU + Residual
  → GCNConv(64, 64) + BN + ReLU + Residual
  → GCNConv(64, 64) + BN + ReLU + Residual
  → Global Mean Pool + Global Add Pool → (128,)
  → Linear(128, 64) → ReLU → Dropout
  → Linear(64, 2) → [mass, strength]
```

**依赖**：需要 `torch-geometric`

**接口**：
```python
gnn = GNNTrainer()
gnn.fit(X_train, y_train, X_val, y_val, n_epochs=200)
# X_train 是指纹数组，内部自动转换为图结构
```

---

## 5. models/inverse/ — 逆向生成模型

### models/inverse/cgan.py — 条件GAN (WGAN-GP)

**架构**：

Generator：
```
Input: (noise z (64,) + properties (2,))
  → Linear(256) → BN → LeakyReLU
  → Linear(512) → BN → LeakyReLU
  → Linear(1024) → BN → LeakyReLU
  → Linear(158) → Sigmoid
  Output: fingerprint (158,) in [0,1]
```

Discriminator：
```
Input: (fingerprint (158,) + properties (2,))
  → Linear(1024) → LeakyReLU → Dropout
  → Linear(512) → LeakyReLU → Dropout
  → Linear(256) → LeakyReLU → Dropout
  → Linear(1)
  Output: scalar score (无Sigmoid，WGAN)
```

**训练**：
- WGAN-GP：梯度惩罚 λ=10
- 判别器更新 n_critic=5 次后生成器更新1次
- 优化器：Adam (lr=1e-4, betas=(0.5, 0.999))

**生成**：
```python
cgan = CGANTrainer()
cgan.fit(fingerprints, properties, n_epochs=200)
new_fps = cgan.generate(target_properties, threshold=0.5)
```

---

### models/inverse/cvae.py — 条件变分自编码器

**架构**：

Encoder：
```
Input: (fingerprint (158,) + properties (2,))
  → Linear(512) → BN → LeakyReLU
  → Linear(256) → BN → LeakyReLU
  → fc_mu → μ (64,)
  → fc_logvar → log σ² (64,)
```

Decoder：
```
Input: (z (64,) + properties (2,))
  → Linear(256) → BN → LeakyReLU
  → Linear(512) → BN → LeakyReLU
  → Linear(1024) → BN → LeakyReLU
  → Linear(158) → Sigmoid
  Output: reconstructed fingerprint (158,)
```

**损失函数**：
```
L = BCE(recon, target) + β × KL(q(z|x) || p(z))
```
- β = 1.0（可调，β-VAE）

**生成**：
```python
cvae = CVAETrainer()
cvae.fit(fingerprints, properties, X_val, y_val, n_epochs=200)
new_fps = cvae.generate(target_properties, threshold=0.5)
```

---

### models/inverse/diffusion.py — 条件扩散模型 (DDPM)

**架构**：

1D U-Net：
```
Input: noisy fingerprint (158,) + timestep t + properties
  → SinusoidalPositionEmbedding(t) → time_emb (128,)
  → Linear(properties) → cond_emb (64,)

  Encoder:
    Conv1d(1, 64) → x1
    ResBlock(64, 128) + time + cond → x2
    AvgPool(2) → x2p
    ResBlock(128, 256) + time + cond → x3
    AvgPool(2) → x3p

  Bottleneck:
    ResBlock(256, 256) + time + cond → h

  Decoder:
    Upsample + cat(h, x3) → ResBlock(512, 128)
    Upsample + cat(h, x2) → ResBlock(256, 64)

  Output: Conv1d(64, 1) → noise_pred (158,)
```

**扩散过程**：
- T = 1000 步
- β schedule: linear from 1e-4 to 0.02
- 前向：x_t = √ᾱ_t × x_0 + √(1-ᾱ_t) × ε
- 反向：逐步去噪，预测噪声 ε

**生成**：
```python
diff = DiffusionTrainer()
diff.fit(fingerprints, properties, X_val, y_val, n_epochs=200)
new_fps = diff.generate(target_properties, threshold=0.5)
# 从纯噪声开始，经过1000步反向扩散
```

---

## 6. utils/ — 工具模块

### utils/maxwell.py — Maxwell准则

```python
def maxwell_criterion(active_elements) -> dict
```

3D铰接框架的Maxwell准则：
- b = 杆件数，j = 关节数
- b - (3j - 6) > 0 → 拉伸主导
- b - (3j - 6) = 0 → 刚性确定
- b - (3j - 6) < 0 → 弯曲主导（假设刚性关节）

---

### utils/validation.py — 结构验证

```python
def validate_design(fingerprint, threshold=0.5) -> dict
```

验证项：
1. `has_elements`: 至少有一条活动元素
2. `connectivity`: 所有元素构成连通图（BFS）
3. `no_isolated_elements`: 无孤立元素（每条元素至少一端共享顶点）

```python
def filter_valid_designs(fingerprints) -> (valid_fps, mask)
```

批量过滤，返回有效设计子集。

---

### utils/metrics.py — 评估指标

```python
def r2_score(y_true, y_pred) -> float
def mae(y_true, y_pred) -> float
def rmse(y_true, y_pred) -> float
def per_target_metrics(y_true, y_pred, target_names) -> dict
```

---

## 7. visualization/ — 可视化模块

### visualization/lattice_3d.py — 3D渲染

使用 PyVista 进行交互式3D渲染：

```python
def visualize_lattice(fingerprint, title, stresses, save_path, show)
```
- 元素渲染为圆柱体（tube radius = 0.75mm）
- 顶点渲染为球体
- 可选：按应力值着色（蓝→红）
- 显示RVE边界框

```python
def visualize_comparison(fingerprints, titles, save_path)
```
多晶格并排对比显示。

---

### visualization/training.py — 训练曲线

```python
def plot_training_curves(train_losses, val_losses, title, save_path)
def plot_gan_losses(g_losses, d_losses, save_path)
def plot_all_training_curves(histories, save_dir)
```

---

### visualization/results.py — 结果分析

```python
def plot_predictions_vs_actual(y_true, y_pred, target_names, model_name, save_path)
```
预测 vs 实际散点图，标注R²值。

```python
def plot_pareto_front(masses, strengths, generated_masses, generated_strengths, save_path)
```
质量-强度 Pareto 前沿图。

```python
def plot_latent_space(z, labels, method, save_path)
```
隐空间 t-SNE/UMAP 可视化。

---

### visualization/comparison.py — 模型对比

```python
def plot_model_comparison(metrics, save_path)
```
R²/MAE/RMSE 柱状图对比。

```python
def plot_inverse_model_comparison(generated_fps, valid_ratios, save_path)
```
逆向模型生成质量对比（平均元素数、有效比例）。

```python
def plot_force_displacement(force_disp, title, save_path)
```
力-位移曲线。

---

## 8. main.py — CLI入口

### 命令结构

```
main.py
├── info              # 显示RVE信息
├── generate          # 生成数据集
│   ├── --n-samples   # 样本数 (default: 1500)
│   ├── --min-elements # 最小元素数 (default: 5)
│   ├── --max-elements # 最大元素数 (default: 60)
│   └── --ansys       # 使用ANSYS
├── train-forward     # 训练正向模型
│   ├── --models      # mlp gpr gnn
│   └── --epochs      # 训练轮数
├── train-inverse     # 训练逆向模型
│   ├── --models      # cgan cvae diffusion
│   └── --epochs
├── generate-designs  # 生成新设计
│   ├── --target-mass
│   ├── --target-strength
│   └── --n-generate
├── visualize         # 生成可视化
└── pipeline          # 一键全流程
    ├── --n-samples
    └── --epochs
```

### 数据流

```
generate → data/lattice_dataset.csv
                ↓
train-forward → output/models/{mlp,gpr,gnn}_forward.*
                ↓
train-inverse → output/models/{cgan,cvae,diffusion}.*
                ↓
generate-designs → data/generated_{cgan,cvae,diffusion}.csv
                ↓
visualize → output/visualization/*.png
```
