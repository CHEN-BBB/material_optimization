# Lattice Unit Cell Optimization Framework

基于机器学习的3D晶格单元逆向设计框架，复现并创新于论文中的晶格结构优化方法。

## 研究背景

本项目实现了一个完整的晶格结构逆向设计管线：

1. **数据生成**：基于27顶点代表性体积元素（RVE）生成随机晶格构型
2. **有限元仿真**：通过ANSYS PyMAPDL或Python桁架有限元进行单轴压缩模拟
3. **正向回归**：使用MLP、GPR、GNN预测晶格的质量和抗压强度
4. **逆向生成**：使用CGAN、CVAE、Diffusion生成满足目标性能的新晶格设计
5. **验证筛选**：Maxwell准则分类 + 结构连通性验证

## 技术参数

| 参数 | 值 |
|------|-----|
| RVE尺寸 | 20×20×20 mm |
| 顶点网格 | 3×3×3 = 27个顶点 |
| 可能元素总数 | 158条（26邻接） |
| 桁架直径 | 1.5 mm |
| 材料 | PLA（聚乳酸） |
| 弹性模量 | 1.42 GPa |
| 泊松比 | 0.3 |
| 密度 | 1200 kg/m³ |
| 抗拉强度 | 33 MPa |
| 抗压强度 | 48 MPa |

## 安装

```bash
# 创建conda环境
conda create -n material_optimization python=3.10
conda activate material_optimization

# 安装依赖
pip install torch torchvision
pip install torch-geometric          # GNN模型需要
pip install scikit-learn numpy scipy pandas matplotlib seaborn tqdm
pip install pyvista                   # 3D可视化
pip install ansys-mapdl-core         # ANSYS仿真（可选）
```

## 使用方法

### 查看RVE信息

```bash
python main.py info
```

输出RVE配置、元素类型分布、材料参数等。

### 生成数据集

```bash
# 生成1500个样本（论文规模）
python main.py generate --n-samples 1500

# 快速实验用100个样本
python main.py generate --n-samples 100

# 使用ANSYS仿真（需安装ANSSYS）
python main.py generate --n-samples 1500 --ansys
```

输出：`data/lattice_dataset.csv`，包含158维指纹向量 + 质量 + 抗压强度。

### 训练正向回归模型

```bash
# 训练所有模型
python main.py train-forward --models mlp gpr gnn --epochs 200

# 只训练MLP和GPR（不需要torch-geometric）
python main.py train-forward --models mlp gpr --epochs 200
```

输出：
- 模型权重保存至 `output/models/`
- 训练曲线保存至 `output/visualization/`
- 终端打印R²、MAE、RMSE指标

### 训练逆向生成模型

```bash
# 训练所有逆向模型
python main.py train-inverse --models cgan cvae diffusion --epochs 200

# 只训练CVAE
python main.py train-inverse --models cvae --epochs 200
```

### 逆向设计生成

```bash
# 生成目标质量0.001kg、抗压强度20MPa的晶格设计
python main.py generate-designs --target-mass 0.001 --target-strength 20 --n-generate 100
```

输出：
- 生成的指纹保存至 `data/generated_*.csv`
- 验证结果（有效比例、弯曲/拉伸主导分类）
- 对比可视化保存至 `output/visualization/`

### 可视化

```bash
python main.py visualize
```

生成：
- 3D晶格结构渲染（PyVista）
- 数据集属性分布图
- 训练损失曲线
- 预测vs实际散点图
- Pareto前沿图

### 一键运行全流程

```bash
python main.py pipeline --n-samples 100 --epochs 50
```

依次执行：数据生成 → 正向训练 → 逆向训练 → 设计生成 → 可视化。

## 项目结构

```
material_optimization/
├── config.py                    # 全局配置
├── main.py                      # CLI入口
├── requirements.txt
├── README.md
├── data/
│   ├── rve.py                   # RVE构建与元素枚举
│   ├── fingerprint.py           # 指纹编码/解码
│   └── dataset.py               # 数据集生成与加载
├── simulation/
│   ├── material.py              # PLA材料模型
│   ├── fea.py                   # 有限元求解器
│   └── compression.py           # 压缩测试
├── models/
│   ├── forward/
│   │   ├── mlp.py               # 多层感知机
│   │   ├── gpr.py               # 高斯过程回归
│   │   └── gnn.py               # 图神经网络
│   └── inverse/
│       ├── cgan.py              # 条件GAN (WGAN-GP)
│       ├── cvae.py              # 条件变分自编码器
│       └── diffusion.py         # 条件扩散模型 (DDPM)
├── visualization/
│   ├── lattice_3d.py            # 3D晶格渲染
│   ├── training.py              # 训练曲线
│   ├── results.py               # 结果分析图
│   └── comparison.py            # 模型对比图
└── utils/
    ├── maxwell.py               # Maxwell准则
    ├── validation.py            # 结构验证
    └── metrics.py               # 评估指标
```

## 模型说明

### 正向回归

| 模型 | 输入 | 输出 | 特点 |
|------|------|------|------|
| MLP | 指纹向量 (158,) | 质量, 强度 | 快速训练，需要较多数据 |
| GPR | 指纹向量 (158,) | 质量, 强度 | 小样本表现好，提供不确定性估计 |
| GNN | 图结构 (27节点, 158边) | 质量, 强度 | 利用拓扑信息，泛化能力强 |

### 逆向生成

| 模型 | 条件 | 输出 | 特点 |
|------|------|------|------|
| CGAN | 目标质量, 强度 | 指纹向量 | WGAN-GP训练稳定 |
| CVAE | 目标质量, 强度 | 指纹向量 | 隐空间可插值，支持多样性生成 |
| Diffusion | 目标质量, 强度 | 指纹向量 | 生成质量最高，训练较慢 |

### 验证流程

生成的设计经过以下验证：

1. **连通性检查**：所有元素形成单一连通分量
2. **孤立元素检查**：每个元素至少一端与其他元素共享顶点
3. **Maxwell准则**：
   - b > 3j - 6：拉伸主导（stretching dominant）
   - b = 3j - 6：刚性确定
   - b < 3j - 6：弯曲主导（bending dominant）

## 参考文献

- Maxwell, J.C. (1864). "On the calculation of the equilibrium of stiff structures."
- Gibson, L.J., Ashby, M.F. (1997). "Cellular Solids: Structure and Properties."
- Goodfellow, I. et al. (2014). "Generative Adversarial Nets."
- Ho, J. et al. (2020). "Denoising Diffusion Probabilistic Models."
