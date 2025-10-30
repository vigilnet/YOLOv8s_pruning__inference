## 对yolov8s非结构化剪枝的性能比较
**该项目通过对yolov8s进行L1正则化训练使部分通道参数接近于0，从而对不重要的通道进行剪枝操作，分别导出fp32/fp16; gpu/cpu 的onnx模型。最后使用onnx框架推理比较性能。**

### 环境配置：
* GPU:4090
* 数据集: coco128 （数据量小，快速验证流程；可按需使用实际需要的数据集）
* 库：
```plaintxt
        python = 3.9.24
        torch: 2.8.0+cu126 (PyTorch深度学习框架)
        ultralytics: 8.3.222 (YOLOv8的核心库)
        onnx: 1.19.1 (开放式神经网络交换格式)
        onnxruntime-gpu: 1.19.2 (ONNX模型GPU推理)
```

### 结果：


#### YOLOv8模型各阶段性能对比

## 🚀 模型性能总览

### 整体FPS对比表

| 模型名称 | 精度 | 推理引擎 | 整体FPS | 总耗时(秒) | 性能排名 |
|---------|------|----------|---------|------------|----------|
| yolov8s_coco128_prune_gpu_fp32 | FP32 | GPU | **20.86** | 65.16 | 🥇 **第1名** |
| yolov8s_coco128_initial_gpu_fp32 | FP32 | GPU | 17.47 | 77.78 | 🥈 第2名 |
| yolov8s_coco128_L1train_gpu_fp32 | FP32 | GPU | 17.29 | 78.61 | 🥉 第3名 |
| yolov8s_coco128_initial_gpu_fp16 | FP16 | GPU | 16.30 | 83.36 | 第4名 |
| yolov8s_coco128_prune_gpu_fp16 | FP16 | GPU | 16.26 | 83.59 | 第5名 |
| yolov8s_coco128_L1train_gpu_fp16 | FP16 | GPU | 16.21 | 83.83 | 第6名 |
| yolov8s_coco128_prune_cpu_fp32 | FP32 | CPU | 12.40 | 109.57 | 第7名 |
| yolov8s_coco128_initial_cpu_fp32 | FP32 | CPU | 11.90 | 114.22 | 第8名 |
| yolov8s_coco128_L1train_cpu_fp32 | FP32 | CPU | 11.55 | 117.65 | 第9名 |

### 📊 各阶段耗时分析表 (单位: ms)

| 模型名称 | 前处理 | 推理 | 后处理 | 总耗时 |
|---------|--------|------|--------|--------|
| **yolov8s_coco128_prune_gpu_fp32** | 3.04 | **19.7** | 23.82 | **46.56** |
| yolov8s_coco128_initial_gpu_fp32 | 2.99 | 28.8 | 24.01 | 55.80 |
| yolov8s_coco128_L1train_gpu_fp32 | 3.09 | 29.0 | 23.88 | 55.97 |
| yolov8s_coco128_initial_gpu_fp16 | 7.30 | 28.1 | 23.92 | 59.32 |
| yolov8s_coco128_prune_gpu_fp16 | 7.37 | 28.6 | 24.01 | 60.00 |
| yolov8s_coco128_L1train_gpu_fp16 | 7.33 | 28.5 | 24.16 | 60.00 |
| yolov8s_coco128_prune_cpu_fp32 | 3.00 | 44.2 | 33.40 | 80.60 |
| yolov8s_coco128_initial_cpu_fp32 | 2.96 | 49.6 | 31.47 | 83.03 |
| yolov8s_coco128_L1train_cpu_fp32 | 3.01 | 50.2 | 33.39 | 86.60 |


**yolov8s_coco128_prune_gpu_fp32.onnx** 表现最佳，主要优势：

- ✅ **最快推理速度**: 19.7ms (相比原版28.8ms提升31%)
- ✅ **最高FPS**: 20.86 FPS
- ✅ **最佳前处理**: 3.04ms
- ✅ **剪枝效果显著**: 推理时间减少32%

### **FP16 vs FP32在GPU上的表现**
- FP32整体优于FP16 (17-21 FPS vs 16 FPS)
- FP16前处理时间明显更长 (7.3ms vs 3.0ms)
  个人认为是onnx框架下，4090的FP16的算子优化没FP32好


### **各阶段耗时分布**
- **后处理**是主要瓶颈 (23-33ms)
- 推理时间占比: 40-60%
- 前处理相对稳定 (3-7ms)



### 操作：

#### 使用默认训练（该步可以省略）
* 这一步的主要目的是不启用L1正则化的情况下训练，得到参数分布，和启用L1正则化参数分布作比较
* 训练模型
运行 train_uncons/train_uncons.py
* 按照需要（GPU/CPU? 量化？不量化？）将模型导出为onnx格式
运行 train_uncons/tran_to_onnx.py

#### 进行L1正则化训练
* 运行train_l1/train_l1.py
这个脚本重载了反向传播的trainer类，避免了修改ultralytics源码，开箱即用即可。
* 按照需要（GPU/CPU? 量化？不量化？）将模型导出为onnx格式
运行train_uncons/tran_to_onnx.py

#### 剪枝：
* 运行剪枝脚本prune/prune.py
这个脚本加载正则化约束训练后的模型进行剪枝
* 按照需要（GPU/CPU? 量化？不量化？）将剪枝后模型导出为onnx格式
prune/tran_to_onnx.py

#### 微调
由于剪枝后权重和通道发生变化，原来的权重肯定不适用了，需要再进行一次微调训练。由于这个项目主要研究剪枝，故省去了这一步，可以参考其它项目的做法。
* 主要是<u>加载剪枝后的模型</u>再训练几轮即可。

#### 推理性能比较
运行inference/inference.py即可，其中的test_video.mp4可以放任何视频，不需要预处理，脚本会先将视频处理成640*640大小再推理

#### L1正则化参数分布变化
如果有训练原始模型，可以使用analyze_model/model_param_analysis.py来查看正则化前后参数分布的变化。