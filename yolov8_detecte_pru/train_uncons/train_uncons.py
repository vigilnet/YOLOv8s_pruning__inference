from ultralytics import YOLO
import os
# os.environ["CUDA_VISIBLE_DEVICES"]="0,1" 

root = os.getcwd()
## 配置文件路径
dataset_yaml   = os.path.join(root, "../ultralytics/ultralytics/cfg/datasets/coco128.yaml")
name_pretrain = os.path.join(root, "yolov8s.pt")
save_path = os.path.join(root, "models")
# train the model
model = YOLO(name_pretrain) 
model.train(data=dataset_yaml, 
            device="0,1", 
            epochs=500,
            patience=50,
            imgsz=640, 
            batch=32, 
            workers=16, 
            amp=False, 
            save_period=25,
            name = save_path)  


