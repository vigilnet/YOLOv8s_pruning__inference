import onnx
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict


plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]  # 支持中文显示


def extract_layer_parameters(model_path):
    """从ONNX模型中提取卷积层权重（用于L1效果分析）"""
    try:
        model = onnx.load(model_path)
        conv_params = {}  # 键: 层名称, 值: 扁平化的权重数组
        for init in model.graph.initializer:
            # 筛选卷积层权重（YOLOv8使用"cv"或"conv"前缀标识卷积层）
            if ".weight" in init.name and ("conv" in init.name or "cv" in init.name):
                layer_name = init.name.split(".weight")[0]
                param_array = onnx.numpy_helper.to_array(init)
                conv_params[layer_name] = param_array.flatten()
        return conv_params
    except Exception as e:
        print(f"加载模型 {model_path} 失败: {e}")
        return {}


def calculate_sparsity(params, threshold=0.01):
    """计算稀疏度：绝对值小于阈值的参数占比（百分比）"""
    if params.size == 0:
        return 0.0
    return np.sum(np.abs(params) < threshold) / params.size * 100


def analyze_l1_effect(model_paths):
    # 1. 按单个模型提取参数（不合并）
    model_data = []
    for path in model_paths:
        filename = path.split('/')[-1]
        # 根据路径关键字分类模型
        if "train_uncons" in path and "initial" in path:
            category = "Original_Training"  # 无正则化
        elif "train_l1" in path and "L1train" in path:
            category = "L1_Regularized_Training"  # L1正则化
        else:
            continue  # 跳过剪枝模型
        
        # 提取当前模型的卷积层权重
        conv_params = extract_layer_parameters(path)
        if conv_params:
            all_weights = np.concatenate(list(conv_params.values()))
            # 存储单个模型的完整数据（不合并）
            model_data.append({
                "filename": filename,
                "category": category,
                "all_weights": all_weights,
                "layer_params": conv_params,
                "sparsity": calculate_sparsity(all_weights),
                "mean_abs": np.mean(np.abs(all_weights)),
                "std": np.std(all_weights)
            })
            print(f"✅ 已加载 {category} - {filename}: {all_weights.size} 个卷积权重")

    if not model_data:
        print("❌ 未找到有效模型数据")
        return

    # 2. 打印单个模型的核心统计指标
    print("\n" + "="*70)
    print("L1正则化效果指标（卷积层）- 按单个模型统计")
    print("="*70)
    for model in model_data:
        print(f"\n模型: {model['filename']}")
        print(f"类别: {model['category']}")
        print(f"  稀疏度（|value| < 0.01）: {model['sparsity']:.4f}%")
        print(f"  权重绝对值的均值: {model['mean_abs']:.6f}")
        print(f"  权重标准差: {model['std']:.6f}")

    # 3. 可视化：对比不同类别的模型参数分布
    categories = list({m["category"] for m in model_data})
    if len(categories) >= 2:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # 子图1：零值附近的权重分布（聚焦|value| < 0.1）
        for cat in categories:
            cat_models = [m for m in model_data if m["category"] == cat]
            # 每个模型的权重分布单独绘制
            for idx, model in enumerate(cat_models):
                weights = model["all_weights"]
                near_zero = weights[np.abs(weights) < 0.1]
                label = f"{cat}（{model['filename'].split('_')[0]}）" if idx == 0 else None
                ax1.hist(
                    near_zero, bins=100, alpha=0.5, 
                    label=label, density=True
                )
        ax1.set_xlabel("卷积权重值（|value| < 0.1）")
        ax1.set_ylabel("密度")
        ax1.set_title("零值附近的权重分布（L1敏感区域）")
        ax1.legend()
        ax1.grid(alpha=0.3)

        # 子图2：稀疏度与权重绝对值均值对比
        x_ticks = []
        sparsities = []
        mean_abs_values = []
        labels = []
        
        for i, model in enumerate(model_data):
            x_ticks.append(i)
            sparsities.append(model["sparsity"])
            mean_abs_values.append(model["mean_abs"])
            labels.append(f"{model['category'].split('_')[0]}\n{model['filename'].split('_gpu')[0].split('_cpu')[0]}")
        
        width = 0.35
        bars1 = ax2.bar([x - width/2 for x in x_ticks], sparsities, width, 
                       label="稀疏度（%）", color="#2E86AB")
        ax2_twin = ax2.twinx()
        bars2 = ax2_twin.bar([x + width/2 for x in x_ticks], mean_abs_values, width, 
                           label="权重绝对值均值", color="#A23B72")
        
        # 添加数值标签
        for bar in bars1:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f"{height:.2f}%", ha="center", fontsize=8)
        for bar in bars2:
            height = bar.get_height()
            ax2_twin.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                        f"{height:.4f}", ha="center", fontsize=8)
        
        ax2.set_xlabel("模型")
        ax2.set_ylabel("稀疏度（%）", color="#2E86AB")
        ax2_twin.set_ylabel("权重绝对值均值", color="#A23B72")
        ax2.set_xticks(x_ticks)
        ax2.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax2.tick_params(axis="y", labelcolor="#2E86AB")
        ax2_twin.tick_params(axis="y", labelcolor="#A23B72")
        ax2.set_title("L1正则化效果对比（按单个模型）")
        ax2.grid(alpha=0.3)
        
        # 合并图例
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_twin.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

        plt.tight_layout()
        plt.savefig("l1_regularization_analysis_fixed.png", dpi=300, bbox_inches="tight")
        print("\n📊 可视化结果已保存为 'l1_regularization_analysis.png'")

    # 4. 层-wise稀疏度分析（每个模型的前10层）
    print("\n" + "="*70)
    print("层-wise稀疏度分析（前10个卷积层，阈值=0.01）")
    print("="*70)
    
    for model in model_data:
        print(f"\n模型: {model['filename']}（{model['category']}）")
        print(f"{'层序号':<10} {'层名称':<25} {'稀疏度':<10}")
        print("-" * 50)
        # 按层名称排序，取前10层
        sorted_layers = sorted(model["layer_params"].keys())[:10]
        for idx, layer_name in enumerate(sorted_layers, 1):
            weights = model["layer_params"][layer_name]
            layer_sparsity = calculate_sparsity(weights)
            print(f"{idx:<10} {layer_name:<25} {layer_sparsity:.4f}%")


if __name__ == "__main__":
    model_paths = [
        "/home/zzr/yolov8_prune/yolov8_detecte_pru_III/train_uncons/models/onnx/yolov8s_coco128_initial_cpu_fp32.onnx",
        "/home/zzr/yolov8_prune/yolov8_detecte_pru_III/train_uncons/models/onnx/yolov8s_coco128_initial_gpu_fp16.onnx",
        "/home/zzr/yolov8_prune/yolov8_detecte_pru_III/train_uncons/models/onnx/yolov8s_coco128_initial_gpu_fp32.onnx",
        "/home/zzr/yolov8_prune/yolov8_detecte_pru_III/train_l1/models/onnx/yolov8s_coco128_L1train_cpu_fp32.onnx",
        "/home/zzr/yolov8_prune/yolov8_detecte_pru_III/train_l1/models/onnx/yolov8s_coco128_L1train_gpu_fp16.onnx",
        "/home/zzr/yolov8_prune/yolov8_detecte_pru_III/train_l1/models/onnx/yolov8s_coco128_L1train_gpu_fp32.onnx"
    ]
    analyze_l1_effect(model_paths)