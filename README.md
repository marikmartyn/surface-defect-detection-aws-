# Automated Surface Defect Detection Pipeline (PyTorch, ONNX, AWS)

End-to-end visual quality inspection system for precision manufactured components using a ResNet-50 U-Net segmentation model, ONNX Runtime inference, and serverless AWS deployment.

## Architecture
Streamlit UI -> Amazon API Gateway -> AWS Lambda (Docker + ONNX Runtime) -> Amazon S3
