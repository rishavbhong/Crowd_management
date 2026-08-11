# P2PNet Crowd Analytics - Important Commands

This document contains all the important commands for training, testing, benchmarking, and running inference with the P2PNet Crowd Analytics project.

## 1. Installation

Install all the required Python dependencies:
```bash
pip install -r requirements.txt
```

## 2. Training

### Standard Training (SHTechA with VGG16-BN)
```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
    --data_root ./data \
    --dataset_file SHHA \
    --epochs 3500 \
    --lr_drop 3500 \
    --output_dir ./logs \
    --checkpoints_dir ./weights \
    --tensorboard_dir ./logs \
    --lr 0.0001 \
    --lr_backbone 0.00001 \
    --batch_size 8 \
    --eval_freq 1 \
    --gpu_id 0
```

### Training with Automatic Mixed Precision (AMP)
```bash
python train.py --data_root ./data --backbone vgg16_bn --amp
```

### Training with BiFPN and ConvNeXt-Tiny
```bash
python train.py --data_root ./data --backbone convnext_tiny --fpn_type bifpn
```

## 3. Inference & Demos

### Single-Image Inference
Run the model on a single image and visualize the results:
```bash
python run_demo.py --img vis/demo1.jpg --weight_path weights/SHTechA.pth
```

### Video Inference with Analytics
Run inference on a video file with full temporal smoothing and analytics tracking, saving the results to a CSV file:
```bash
python run_video.py --weight_path weights/SHTechA.pth --source video.mp4 --save_csv out.csv
```

### Testing on a Dataset
Test the trained model on the evaluation dataset and generate visualizations in the output directory:
```bash
CUDA_VISIBLE_DEVICES=0 python run_test.py --weight_path ./weights/SHTechA.pth --output_dir ./logs/
```

## 4. Evaluation & Benchmarking

### Full Evaluation
Evaluate the model to calculate MAE, RMSE, and localization metrics (Precision/Recall/F1) on the dataset:
```bash
python evaluate.py --weight_path weights/SHTechA.pth --data_root ./data
```

### Profiling and Benchmarking
Profile FPS, latency, VRAM usage, and FLOPs for the model (includes FP16 vs FP32 comparison):
```bash
python benchmark.py --weight_path weights/SHTechA.pth
```

## 5. Export

### ONNX Export
Export the PyTorch model to ONNX format with dynamic axes and FP16 support:
```bash
python export_onnx.py --weight_path weights/SHTechA.pth
```
