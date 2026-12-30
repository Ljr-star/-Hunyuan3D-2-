import os
from config import PipelineConfig
from train import train_pipeline
from visualize import AssetExporterAndVisualizer


def main():
    print("================================================================")
    print("  Hunyuan3D-2 动画角色概念设计向可编辑三维资产自动化转化管线  ")
    print("================================================================")

    # 1. 加载配置
    cfg = PipelineConfig()
    visualizer = AssetExporterAndVisualizer(cfg.results_dir)

    # 2. 执行联合优化生成管线
    results = train_pipeline()

    # 3. 导出中间与最终成果资产
    visualizer.export_quad_mesh_obj(
        results["deformed_vertices"],
        results["faces"],
        filename="05_final/character_quad_rigged.obj"
    )



if __name__ == "__main__":
    main()