# Software and hardware

Recorded 2026-12-10 with the command in docs (python -c "...__version__...").

## Training PC (all experiments except the Mac share of the Rashid reproduction)

- Windows 11 (build 26300), Python 3.11.9
- PyTorch 2.11.0 (CUDA 12.8, cuDNN 9.19), torchvision 0.26.0, timm 1.0.31, transformers 5.24.1
- NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, Pillow 13.0.0, OpenCV 5.1.0, pandas 3.1.1, matplotlib 3.11.2
- GPU: NVIDIA GeForce RTX 3080 (10 GB)

## Mac (Rashid reproduction: regrouped release and split v1; residual-copy scan)

- macOS 26.6 (arm64), Python 3.9.6
- PyTorch 2.8.0 (MPS backend), torchvision 0.23.0, timm 1.0.30, transformers 4.57.6
- NumPy 2.0.2, SciPy 1.13.1, Pillow 11.3.0, OpenCV 5.1.0
- Apple M5, 8-core GPU, 16 GB
