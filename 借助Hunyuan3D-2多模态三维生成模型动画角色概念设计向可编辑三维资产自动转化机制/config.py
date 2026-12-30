import os
from dataclasses import dataclass


@dataclass
class PipelineConfig:
    # 路径配置
    project_root: str = os.path.dirname(os.path.abspath(__file__))
    data_dir: str = os.path.join(project_root, "Data_Example")
    results_dir: str = os.path.join(project_root, "results")

    # 隐式特征维度
    triplane_resolution: int = 256
    feature_dim: int = 256
    num_parts: int = 8  # 语义部件数（头、躯干、四肢等）

    # 重拓扑超参数
    init_quad_faces: int = 384  # 立方体三次细分后的初始四边形面数
    target_faces: int = 14000  # 目标工业级四边形面数
    deform_blocks: int = 3  # 级联残差变形块数量

    # 骨架与绑定参数
    num_joints: int = 23  # 标准角色关节数
    gat_heads: int = 8  # 图注意力头数
    geodesic_bandwidth: float = 0.20  # 测地距离衰减带宽 eta

    # 联合损失函数权重 (对应论文超参数)
    lambda_fit: float = 1.0  # 几何拟合损失权重
    lambda_quad: float = 0.5  # 四边形正则化损失权重
    lambda_joint: float = 0.8  # 关节热力图回归损失权重
    lambda_skin: float = 1.2  # 测地蒙皮传播损失权重

    # 训练与优化配置
    learning_rate: float = 1e-4
    epochs: int = 100
    batch_size: int = 4
    device: str = "cuda"  # "cuda" 或 "cpu"

    def __post_init__(self):
        # 自动创建输出子目录
        for sub_dir in ["01_priors", "02_topology", "03_skeleton", "04_skinning", "05_final"]:
            os.makedirs(os.path.join(self.results_dir, sub_dir), exist_ok=True)