import torch
import torch.nn as nn
import torch.nn.functional as F


class DifferentiableQuadDeformer(nn.Module):
    """可微重拓扑分支：驱动模板四边形网格变形并计算共面性与均匀性正则化损失"""

    def __init__(self, in_dim=256):
        super().__init__()
        self.offset_net = nn.Sequential(
            nn.Linear(in_dim + 3, 128),
            nn.ReLU(),
            nn.Linear(128, 3)
        )

    def compute_quad_regularization(self, vertices, faces):
        """计算四边形共面性损失 L_coplanar 与边长均匀性损失 L_uniform"""
        # 取四边形四个顶点 a, b, c, d
        v_a = vertices[:, faces[:, 0]]
        v_b = vertices[:, faces[:, 1]]
        v_c = vertices[:, faces[:, 2]]
        v_d = vertices[:, faces[:, 3]]

        # 面片共面性：向量 (c-a) 与 [(b-a) x (d-a)] 的混合积（六倍四面体体积）
        cross_prod = torch.cross(v_b - v_a, v_d - v_a, dim=-1)
        coplanar_vol = torch.sum((v_c - v_a) * cross_prod, dim=-1)
        l_coplanar = torch.mean(coplanar_vol ** 2)

        # 边长均匀性方差
        e1 = torch.norm(v_b - v_a, dim=-1)
        e2 = torch.norm(v_c - v_b, dim=-1)
        e3 = torch.norm(v_d - v_c, dim=-1)
        e4 = torch.norm(v_a - v_d, dim=-1)
        edges = torch.stack([e1, e2, e3, e4], dim=-1)
        l_uniform = torch.mean(torch.var(edges, dim=-1))

        return l_coplanar + 0.5 * l_uniform

    def forward(self, template_vertices, features, faces):
        x = torch.cat([template_vertices, features], dim=-1)
        offsets = self.offset_net(x)
        deformed_vertices = template_vertices + offsets
        l_quad = self.compute_quad_regularization(deformed_vertices, faces)
        return deformed_vertices, l_quad


class GraphAttentionJointPredictor(nn.Module):
    """图注意力驱动关节点回归分支：预测关节位置热力图"""

    def __init__(self, in_dim=256, num_joints=23, heads=8):
        super().__init__()
        self.num_joints = num_joints
        self.gat_layer = nn.Linear(in_dim + 3 , 128)  # 位置 + 法向/语义 + 特征
        self.heatmap_head = nn.Linear(128, num_joints)

    def forward(self, vertices, node_features):
        x = torch.cat([vertices, node_features], dim=-1)
        h = F.elu(self.gat_layer(x))
        heatmaps = torch.sigmoid(self.heatmap_head(h))  # (B, N, J)
        return heatmaps


class GeodesicSkinningRegressor(nn.Module):
    """测地约束蒙皮权重回归分支"""

    def __init__(self, in_dim=23, num_joints=23):
        super().__init__()
        self.weight_net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_joints)
        )

    def forward(self, node_features, geodesic_matrix, eta=0.20):
        raw_weights = self.weight_net(node_features)
        skinning_weights = F.softmax(raw_weights, dim=-1)  # (B, N, J)

        # 测地传播约束损失 L_geo
        # W_diff: (B, N, N, J)
        w_expand_i = skinning_weights.unsqueeze(2)
        w_expand_j = skinning_weights.unsqueeze(1)
        weight_diff = torch.norm(w_expand_i - w_expand_j, dim=-1) ** 2

        geo_decay = torch.exp(- (geodesic_matrix ** 2) / (2 * (eta ** 2)))
        l_geo = torch.mean(weight_diff * geo_decay)

        return skinning_weights, l_geo