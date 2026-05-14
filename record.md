原始2000个样例：
Compressive Strength Distribution (MPa):
  Range       Count  Percent
  --------------------------
  0-2           472    23.6%
  2-4           489    24.4%
  4-6           372    18.6%
  6-8           243    12.2%
  8-10          144     7.2%
  10+           280    14.0%
  --------------------------
  Total        2000
  Mean: 5.88 MPa, Std: 6.36 MPa, Max: 60.83 MPa

Forward Model Comparison:
  MLP:
    mass: R2=0.9917, MAE=0.0000, RMSE=0.0000
    compressive_strength: R2=0.5738, MAE=1.9028, RMSE=3.2828
  GPR:
    mass: R2=1.0000, MAE=0.0000, RMSE=0.0000
    compressive_strength: R2=0.5410, MAE=2.1096, RMSE=3.4068
  GNN:
    mass: R2=0.8320, MAE=0.0001, RMSE=0.0001
    compressive_strength: R2=0.3760, MAE=2.7321, RMSE=3.9725

--graph-features：
Forward Model Comparison:
  MLP:
    mass: R2=0.9967, MAE=0.0000, RMSE=0.0000
    compressive_strength: R2=0.6019, MAE=1.9056, RMSE=3.1728
  GPR:
    mass: R2=1.0000, MAE=0.0000, RMSE=0.0000
    compressive_strength: R2=0.5336, MAE=2.1390, RMSE=3.4342
  GNN:
    mass: R2=0.8149, MAE=0.0001, RMSE=0.0001
    compressive_strength: R2=0.3953, MAE=2.8160, RMSE=3.9103

--models mlp --log-strength
MLP:
    mass: R2=0.9955, MAE=0.0000, RMSE=0.0000
    compressive_strength: R2=0.6850, MAE=1.7091, RMSE=2.8222

最优先：降低标签噪声（增大 N_SUBSTEPS、改进峰值检测）提升力-位移曲线的质量
其次：考虑用图特征替代原始指纹（如 Maxwell 判别、连通分量数、最短路径数等）
数据层面：对 strength 做 log 变换缓解偏斜问题