import torch


class SkeletalLBSDeformer:
    """运动学骨架层级与线性混合蒙皮 (LBS) 变形模拟器"""

    def __init__(self, num_joints=23):
        self.num_joints = num_joints

    def nms_joint_extraction(self, heatmaps, vertices, threshold=0.5):
        """从热力图中通过非极大值抑制 (NMS) 提取离散关节点 3D 坐标"""
        B, N, J = heatmaps.shape
        joint_coords = []
        for b in range(B):
            b_joints = []
            for j in range(J):
                max_idx = torch.argmax(heatmaps[b, :, j])
                b_joints.append(vertices[b, max_idx])
            joint_coords.append(torch.stack(b_joints, dim=0))
        return torch.stack(joint_coords, dim=0)  # (B, J, 3)

    def linear_blend_skinning(self, vertices, skinning_weights, transform_matrices):
        """
        LBS 核心计算公式: v''_i = \sum_{k=1}^J w_{i,k} T_k v'_i
        transform_matrices: (B, J, 4, 4) 关节变换矩阵
        """
        B, N, _ = vertices.shape
        homo_verts = torch.cat([vertices, torch.ones(B, N, 1, device=vertices.device)], dim=-1)  # (B, N, 4)

        # (B, N, J, 4)
        transformed_verts = torch.einsum('bjxy,bny->bnjx', transform_matrices, homo_verts)
        # 权重加权求和
        deformed_verts = torch.einsum('bnj,bnjx->bnx', skinning_weights, transformed_verts)
        return deformed_verts[:, :, :3]

    def compute_volume_preservation(self, init_verts, deformed_verts):
        """评估姿态驱动下全关节平均体积保持率 (VPR)"""
        vol_init = torch.abs(torch.det(init_verts[:4]))  # 拟合局部体积
        vol_def = torch.abs(torch.det(deformed_verts[:4]))
        vpr = torch.clamp(vol_def / (vol_init + 1e-8), 0.0, 1.0)
        return torch.mean(vpr)