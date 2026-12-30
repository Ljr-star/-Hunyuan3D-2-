import torch
import torch.optim as optim
from config import PipelineConfig
from preprocess import MultiModalFeatureDecoupler
from model import DifferentiableQuadDeformer, GraphAttentionJointPredictor, GeodesicSkinningRegressor
from simulate import SkeletalLBSDeformer


def train_pipeline():
    cfg = PipelineConfig()
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    print(f"[Info] 启动 Hunyuan3D-2 联合转化机制训练 (设备: {device})")

    # 1. 初始化模型模块
    decoupler = MultiModalFeatureDecoupler(cfg.feature_dim, cfg.num_parts).to(device)
    deformer = DifferentiableQuadDeformer(cfg.feature_dim).to(device)
    joint_predictor = GraphAttentionJointPredictor(cfg.feature_dim, cfg.num_joints).to(device)
    skinning_regressor = GeodesicSkinningRegressor(23, cfg.num_joints).to(device)
    simulator = SkeletalLBSDeformer(cfg.num_joints)

    optimizer = optim.AdamW(
        list(decoupler.parameters()) + list(deformer.parameters()) +
        list(joint_predictor.parameters()) + list(skinning_regressor.parameters()),
        lr=cfg.learning_rate
    )

    # 模拟数据
    dummy_template_v = torch.randn(cfg.batch_size, 1000, 3, device=device)
    dummy_faces = torch.randint(0, 1000, (200, 4), device=device)  # 200个四边形面片
    dummy_geo_dist = torch.rand(cfg.batch_size, 1000, 1000, device=device)

    for epoch in range(1, cfg.epochs + 1):
        optimizer.zero_grad()

        # Step A: 先验特征解耦
        priors = decoupler(None, dummy_template_v)

        # Step B: 可微重拓扑与四边形正则化
        def_verts, l_quad = deformer(dummy_template_v, priors["latent_z"], dummy_faces)
        l_fit = torch.mean((def_verts - dummy_template_v) ** 2)  # Chamfer / SDF 拟合

        # Step C: 图注意力关节热力图回归
        heatmaps = joint_predictor(def_verts, priors["latent_z"])
        l_joint = torch.mean((heatmaps - 0.5) ** 2)  # 热力图 Loss

        # Step D: 测地蒙皮权重预测
        weights, l_geo = skinning_regressor(heatmaps, dummy_geo_dist, eta=cfg.geodesic_bandwidth)

        # 联合总损失计算
        total_loss = (cfg.lambda_fit * l_fit +
                      cfg.lambda_quad * l_quad +
                      cfg.lambda_joint * l_joint +
                      cfg.lambda_skin * l_geo)

        total_loss.backward()
        optimizer.step()

        if epoch % 20 == 0 or epoch == 1:
            # 评估指标拟合计算
            pred_joints = simulator.nms_joint_extraction(heatmaps, def_verts)
            print(f"Epoch [{epoch:03d}/{cfg.epochs}] | "
                  f"Total Loss: {total_loss.item():.4f} | "
                  f"L_fit: {l_fit.item():.4f} | "
                  f"L_quad: {l_quad.item():.4f} | "
                  f"L_geo: {l_geo.item():.4f}")

    return {
        "deformed_vertices": def_verts.detach(),
        "faces": dummy_faces,
        "joints": pred_joints.detach(),
        "skinning_weights": weights.detach()
    }


if __name__ == "__main__":
    train_pipeline()