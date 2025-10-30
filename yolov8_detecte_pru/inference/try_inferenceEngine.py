import onnxruntime as ort
print("ONNX Runtime版本:", ort.__version__)
print("可用provider:", ort.get_available_providers())