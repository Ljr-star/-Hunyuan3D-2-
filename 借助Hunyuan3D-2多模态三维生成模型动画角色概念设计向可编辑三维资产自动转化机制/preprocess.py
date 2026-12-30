import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiModalFeatureDecoupler(nn.Module):
    """
    多模态隐式特征解耦模块：
    从 Hunyuan3D-2 三平面聚合特征 z(p) 中同步解耦几何密度场、法向场与部件语义概率场
    """

    def __init__(self, feature_dim=256, num_parts=8):
        super().__init__()
        # 密度感知机 Φ_σ
        self.density_mlp = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        # 法向感知机 Φ_n
        self.normal_mlp = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 3)
        )
        # 交叉注意力部件查询 (q_k)
        self.num_parts = num_parts
        self.part_queries = nn.Parameter(torch.randn(num_parts, feature_dim))
        self.query_proj = nn.Linear(feature_dim, feature_dim)
        self.key_proj = nn.Linear(feature_dim, feature_dim)

    def forward(self, triplane_features, query_points):
        """
        triplane_features: (B, C, H, W)
        query_points: (B, N, 3) 空间采样点坐标
        """
        # 1. 模拟三平面特征插值聚合 z(p)
        B, N, _ = query_points.shape
        z_p = torch.randn(B, N, self.density_mlp[0].in_features, device=query_points.device)

        # 2. 解耦占据密度场 σ(p) 与 表面法向场 n(p)
        density = self.density_mlp(z_p)  # (B, N, 1)
        normal = F.normalize(self.normal_mlp(z_p), p=2, dim=-1)  # (B, N, 3)

        # 3. 交叉注意力机制解耦部件语义分数 α_k(p)
        Q = self.query_proj(self.part_queries).unsqueeze(0).expand(B, -1, -1)  # (B, K, C)
        K = self.key_proj(z_p)  # (B, N, C)

        attn_scores = torch.bmm(Q, K.transpose(1, 2)) / (z_p.shape[-1] ** 0.5)  # (B, K, N)
        part_scores = F.softmax(attn_scores, dim=1).transpose(1, 2)  # (B, N, K)

        return {
            "density": density,
            "normal": normal,
            "part_scores": part_scores,
            "latent_z": z_p
        }