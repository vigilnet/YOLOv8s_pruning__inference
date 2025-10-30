from ultralytics import YOLO
import torch
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")
print(f"CUDA版本: {torch.version.cuda}")
print(f"GPU数量: {torch.cuda.device_count()}")
print(f"当前设备: {torch.cuda.current_device()}")
print(f"设备名称: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")

model = YOLO("./models/onnx/last.pt")

cuda_available = torch.cuda.is_available()
device = 'cuda:0' if cuda_available else 'cpu'


'''
if(device == 'cuda:0'):
    model.export(format='onnx', 
                     opset=12, 
                     simplify=True, 
                     dynamic=False, 
                     imgsz=640, 
                     device = 0,
                     data = '../ultralytics/cfg/datasets/coco128.yaml' , 
                     name="yolov8s_coco128_L1train_gpu_fp32.onnx")
else:
    print("CUDA不可用，跳过GPU导出。")
'''

'''
if(device == 'cuda:0'):
    model.export(format='onnx', 
                     opset=12, 
                     simplify=True, 
                     dynamic=False, 
                     imgsz=640, 
                     device = 0,
                     half = True ,
                     data = '../ultralytics/cfg/datasets/coco128.yaml' , 
                     name="yolov8s_coco128_L1train_gpu_fp16.onnx")
'''


    
'''
device = 'cpu'
model.export(format='onnx', 
                 opset=12, 
                 simplify=True, 
                 dynamic=False, 
                 imgsz=640, 
                 device = 'cpu',
                 data = 'ultralytics/cfg/datasets/VOC.yaml' , 
                 name="yolov8s_coco128_L1train_cpu_fp32.onnx")
'''


