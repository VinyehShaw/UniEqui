# Installation

Follow the steps below to set up the conda environment and install all required dependencies for **vMFCoOp** (`UniEqui`).

1. **Create and activate a conda environment** (Python 3.10 recommended):
```bash
conda create -n vmfcoop python=3.10 -y
conda activate vmfcoop

# Install PyTorch (>= 2.0.1) and torchvision matching your CUDA version
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
```

2. **Clone the repository and install Python dependencies**:
```bash
git clone https://github.com/VinyehShaw/UniEqui.git
cd UniEqui/

pip install -r requirements.txt
```

3. **Install local `Dassl.pytorch` and `vmfcoop` packages**:
```bash
pip install -e Dassl.pytorch/
pip install -e .
```
