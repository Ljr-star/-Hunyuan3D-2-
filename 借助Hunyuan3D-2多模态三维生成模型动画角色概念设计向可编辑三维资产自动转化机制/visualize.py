import os
import numpy as np
import matplotlib.pyplot as plt


class AssetExporterAndVisualizer:
    """可视化中间结果图表与导出工业级可编辑资产 (OBJ/FBX逻辑封装)"""

    def __init__(self, output_dir):
        self.output_dir = output_dir

    def plot_loss_convergence(self, loss_history, save_filename="04_model/loss_curve.png"):
        """绘制拓扑正则化与联合损失收敛曲线图"""
        plt.figure(figsize=(8, 5))
        plt.plot(loss_history, label="Total Joint Loss", color="#1f77b4", linewidth=2)
        plt.title("Quad Topology & Joint Optimization Loss Convergence")
        plt.xlabel("Optimization Epochs")
        plt.ylabel("Loss Value")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()

        save_path = os.path.join(self.output_dir, save_filename)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"[Output] 损失收敛曲线已存至: {save_path}")

    def export_quad_mesh_obj(self, vertices, faces, filename="02_topology/reconstructed_quad.obj"):
        """导出带规整四边形拓扑的网格资产 (OBJ 格式)"""
        save_path = os.path.join(self.output_dir, filename)
        verts_np = vertices[0].cpu().numpy()
        faces_np = faces.cpu().numpy() + 1  # Wavefront OBJ 索引从 1 开始

        with open(save_path, "w") as f:
            f.write("# Hunyuan3D-2 Generated Quad-dominant Mesh\n")
            for v in verts_np:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            for face in faces_np:
                f.write(f"f {face[0]} {face[1]} {face[2]} {face[3]}\n")

        print(f"[Output] 四边形网格资产已导出至: {save_path}")