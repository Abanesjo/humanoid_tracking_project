# Humanoid Body Tracking

John Abanes (`jya9538`)

Pure-Python / PyTorch code for multi-camera 14-keypoint 2D/3D body tracking of a Unitree G1 humanoid robot.

![sample_tracking](docs/fig_montage.png)

## Setup

```bash
conda env create -f environment.yml
conda activate humanoid_tracking
hf download Abanesjo/humanoid_tracking_dataset --repo-type dataset --local-dir dataset
```

## Usage

Run from `humanoid_tracking_project/`:

```bash
python src/prepare_data.py
python src/train.py --epochs 35
python src/evaluate.py
```
