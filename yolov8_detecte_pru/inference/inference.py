import cv2
import onnxruntime as ort
import numpy as np
import time
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def preprocess_frame(frame, input_shape=(640, 640), dtype=np.float32):
    """预处理视频帧，支持指定数据类型"""
    img = cv2.resize(frame, input_shape)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    img = img.transpose(2, 0, 1)
    img = np.expand_dims(img, axis=0).astype(dtype)  # 根据模型类型设置数据类型
    return img

def postprocess_output(outputs, input_shape, original_shape, conf_threshold=0.5):
    """后处理模型输出"""
    boxes = outputs[0]
    results = []
    for box in boxes[0]:
        x1, y1, x2, y2, conf, *cls_probs = box
        if conf < conf_threshold:
            continue
        cls_id = np.argmax(cls_probs)
        h, w = original_shape[:2]
        x1 = x1 / input_shape[1] * w
        y1 = y1 / input_shape[0] * h
        x2 = x2 / input_shape[1] * w
        y2 = y2 / input_shape[0] * h
        results.append((int(x1), int(y1), int(x2), int(y2), float(conf), int(cls_id)))
    return results

def infer_video(model_path, video_path, input_shape=(640, 640), conf_threshold=0.5):
    """推理视频并分别统计各阶段速度"""
    # 检查模型是否为FP16类型
    is_fp16 = "fp16" in model_path.lower()
    input_dtype = np.float16 if is_fp16 else np.float32
    print(f"模型数据类型: {'float16' if is_fp16 else 'float32'}")

    # 检查GPU可用性
    available_providers = ort.get_available_providers()
    is_gpu_available = "CUDAExecutionProvider" in available_providers
    print(f"GPU 0 可用性: {'可用' if is_gpu_available else '不可用'}")
    
    # 选择推理引擎
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if (is_gpu_available and "gpu" in model_path.lower()) else ["CPUExecutionProvider"]
    used_providers = [p for p in providers if p in available_providers]
    print(f"模型 {Path(model_path).name} 使用的推理引擎: {used_providers}")
    
    # 创建推理会话
    session = ort.InferenceSession(model_path, providers=used_providers)
    input_name = session.get_inputs()[0].name
    
    # 打开视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {video_path}")
    
    # 性能统计变量
    total_frames = 0
    total_preprocess = 0.0
    total_inference = 0.0
    total_postprocess = 0.0
    
    pre_fps_list = []
    infer_fps_list = []
    post_fps_list = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # 前处理（根据模型类型使用对应数据类型）
        pre_start = time.perf_counter()
        input_tensor = preprocess_frame(frame, input_shape, input_dtype)
        pre_end = time.perf_counter()
        pre_time = pre_end - pre_start
        total_preprocess += pre_time
        
        # 推理
        infer_start = time.perf_counter()
        outputs = session.run(None, {input_name: input_tensor})
        infer_end = time.perf_counter()
        infer_time = infer_end - infer_start
        total_inference += infer_time
        
        # 后处理
        post_start = time.perf_counter()
        postprocess_output(outputs, input_shape, frame.shape, conf_threshold)
        post_end = time.perf_counter()
        post_time = post_end - post_start
        total_postprocess += post_time
        
        # 计算FPS
        if pre_time > 0:
            pre_fps_list.append(1.0 / pre_time)
        if infer_time > 0:
            infer_fps_list.append(1.0 / infer_time)
        if post_time > 0:
            post_fps_list.append(1.0 / post_time)
        
        total_frames += 1
        
        # 进度提示
        if total_frames % 100 == 0:
            print(f"已处理 {total_frames} 帧 - "
                  f"前处理: {pre_time*1000:.1f}ms, "
                  f"推理: {infer_time*1000:.1f}ms, "
                  f"后处理: {post_time*1000:.1f}ms")
    
    cap.release()
    
    # 计算统计结果
    avg_pre_time = total_preprocess / total_frames if total_frames > 0 else 0
    avg_infer_time = total_inference / total_frames if total_frames > 0 else 0
    avg_post_time = total_postprocess / total_frames if total_frames > 0 else 0
    
    avg_pre_fps = total_frames / total_preprocess if total_preprocess > 0 else 0
    avg_infer_fps = total_frames / total_inference if total_inference > 0 else 0
    avg_post_fps = total_frames / total_postprocess if total_postprocess > 0 else 0
    overall_fps = total_frames / (total_preprocess + total_inference + total_postprocess) if (total_preprocess + total_inference + total_postprocess) > 0 else 0
    
    return {
        "model": Path(model_path).name,
        "total_frames": total_frames,
        "total_time": total_preprocess + total_inference + total_postprocess,
        "overall_avg_fps": overall_fps,
        
        # 前处理统计
        "preprocess_total": total_preprocess,
        "preprocess_avg_time": avg_pre_time,
        "preprocess_avg_fps": avg_pre_fps,
        "preprocess_min_fps": min(pre_fps_list) if pre_fps_list else 0,
        "preprocess_max_fps": max(pre_fps_list) if pre_fps_list else 0,
        
        # 推理统计
        "inference_total": total_inference,
        "inference_avg_time": avg_infer_time,
        "inference_avg_fps": avg_infer_fps,
        "inference_min_fps": min(infer_fps_list) if infer_fps_list else 0,
        "inference_max_fps": max(infer_fps_list) if infer_fps_list else 0,
        
        # 后处理统计
        "postprocess_total": total_postprocess,
        "postprocess_avg_time": avg_post_time,
        "postprocess_avg_fps": avg_post_fps,
        "postprocess_min_fps": min(post_fps_list) if post_fps_list else 0,
        "postprocess_max_fps": max(post_fps_list) if post_fps_list else 0,
    }

if __name__ == "__main__":
    model_paths = [
        "/home/zzr/yolov8_prune/yolov8_detecte_pru_III/prune/yolov8s_coco128_prune_gpu_fp32.onnx",
        "/home/zzr/yolov8_prune/yolov8_detecte_pru_III/prune/yolov8s_coco128_prune_gpu_fp16.onnx",
        "/home/zzr/yolov8_prune/yolov8_detecte_pru_III/prune/yolov8s_coco128_prune_cpu_fp32.onnx",
        "/home/zzr/yolov8_prune/yolov8_detecte_pru_III/train_uncons/models/onnx/yolov8s_coco128_initial_cpu_fp32.onnx",
        "/home/zzr/yolov8_prune/yolov8_detecte_pru_III/train_uncons/models/onnx/yolov8s_coco128_initial_gpu_fp16.onnx",
        "/home/zzr/yolov8_prune/yolov8_detecte_pru_III/train_uncons/models/onnx/yolov8s_coco128_initial_gpu_fp32.onnx",
        "/home/zzr/yolov8_prune/yolov8_detecte_pru_III/train_l1/models/onnx/yolov8s_coco128_L1train_cpu_fp32.onnx",
        "/home/zzr/yolov8_prune/yolov8_detecte_pru_III/train_l1/models/onnx/yolov8s_coco128_L1train_gpu_fp16.onnx",
        "/home/zzr/yolov8_prune/yolov8_detecte_pru_III/train_l1/models/onnx/yolov8s_coco128_L1train_gpu_fp32.onnx"
    ]
    
    video_path = "test_video.mp4"
    
    if not Path(video_path).exists():
        raise FileNotFoundError(f"视频文件不存在: {video_path}")
    
    results = []
    for model_path in model_paths:
        if not Path(model_path).exists():
            print(f"警告：模型文件不存在 {model_path}，跳过...")
            continue
        print(f"开始推理模型: {Path(model_path).name}")
        result = infer_video(model_path, video_path)
        results.append(result)
        print(f"模型 {result['model']} 推理完成：整体平均FPS = {result['overall_avg_fps']:.2f}\n")
    
    print("=== 模型各阶段性能对比 ===")
    for res in results:
        print(f"模型: {res['model']}")
        print(f"  总帧数: {res['total_frames']}")
        print(f"  总耗时: {res['total_time']:.2f}秒")
        print(f"  整体平均FPS: {res['overall_avg_fps']:.2f}\n")
        
        print(f"  前处理:")
        print(f"    总耗时: {res['preprocess_total']:.2f}秒")
        print(f"    平均每帧耗时: {res['preprocess_avg_time']*1000:.2f}ms")
        print(f"    平均FPS: {res['preprocess_avg_fps']:.2f} (min: {res['preprocess_min_fps']:.2f}, max: {res['preprocess_max_fps']:.2f})\n")
        
        print(f"  推理:")
        print(f"    总耗时: {res['inference_total']:.2f}秒")
        print(f"    平均每帧耗时: {res['inference_avg_time']*1000:.2f}ms")
        print(f"    平均FPS: {res['inference_avg_fps']:.2f} (min: {res['inference_min_fps']:.2f}, max: {res['inference_max_fps']:.2f})\n")
        
        print(f"  后处理:")
        print(f"    总耗时: {res['postprocess_total']:.2f}秒")
        print(f"    平均每帧耗时: {res['postprocess_avg_time']*1000:.2f}ms")
        print(f"    平均FPS: {res['postprocess_avg_fps']:.2f} (min: {res['postprocess_min_fps']:.2f}, max: {res['postprocess_max_fps']:.2f})\n")