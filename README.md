# CV Assignment 2

This repository contains my submission for Assignment 2 of the Computer Vision course.

## Project Structure

```text
225040099-JiangMeishi-Asgn2/
├── report.pdf
├── README.md
├── requirements.txt
├── code/
│   ├── task1/
│   │   ├── task1.py
│   │   └── task1_experiments.py
│   ├── task2/
│   │   ├── task2.py
│   │   └── task2_experiments.py
│   ├── task3/
│   │   ├── train.py
│   │   ├── test.py
│   │   ├── foundation_eval.py
│   │   ├── depth_model.py
│   │   ├── scannet_dataset.py
│   │   └── metrics.py
│   └── utils/
│       └── (optional, if you later move shared helpers)
├── checkpoints/
│   ├── baseline_best.pth
│   ├── 16e_20k_best.pth
│   ├── 8e_40k_best.pth
│   ├── 4e_80k_best.pth
│   └── 2e_160k_best.pth
└── results/
    ├── task1/
    │   ├── gaussian_result.jpg
    │   ├── task1_filter_grid.png
    │   ├── task1_kernel_heatmaps.png
    │   ├── task1_noise_comparison.png
    │   ├── task1_padding_comparison.png
    │   └── task1_metrics.csv
    ├── task2/
    │   ├── HistEqualization.jpg
    │   ├── LocalHistEqualization.jpg
    │   ├── task2_comparison_grid.png
    │   ├── original_hist_cdf.png
    │   ├── global_hist_cdf.png
    │   ├── local31_hist_cdf.png
    │   └── task2_summary.csv
    └── task3/
        ├── baseline_eval.json
        ├── baseline_vis_grid_labeled.png
        ├── data_scale_loss_curve_with_baseline.png
        ├── foundation_zoedepth.json
        ├── foundation_depth_anything_v2.json
        └── logs/
            ├── train_log_baseline.csv
            ├── train_log_16e_20k.csv
            ├── train_log_8e_40k.csv
            ├── train_log_4e_80k.csv
            └── train_log_2e_160k.csv
```

## Overview

This submission contains three parts:

- **Task 1:** Gaussian filtering implemented from scratch
- **Task 2:** Global and local histogram equalization implemented from scratch
- **Task 3:** Monocular depth estimation on ScanNet, including baseline training, data-scale experiments, and foundation model comparison

This submission does **not** include the ScanNet dataset or the external foundation-model repositories due to size constraints.

## Environment

Recommended environment:

- Python 3.10
- PyTorch >= 2.0
- CUDA-enabled GPU 

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Task 1: Gaussian Filtering

Files:

- `code/task1/task1.py`
- `code/task1/task1_experiments.py`

### Run basic filtering

```bash
python code/task1/task1.py
```

### Run experiments

```bash
python code/task1/task1_experiments.py --image code/task1/Lena-RGB.jpg --output_dir results/task1
```

### Main outputs

- Gaussian filtered image
- Comparison of different `(kernel size, sigma)` settings
- Gaussian kernel heatmaps
- Padding comparison
- Noise smoothing comparison
- Quantitative metrics table

## Task 2: Histogram Equalization

Files:

- `code/task2/task2.py`
- `code/task2/task2_experiments.py`

### Run basic histogram equalization

```bash
python code/task2/task2.py
```

### Run experiments

```bash
python code/task2/task2_experiments.py --image code/task2/moon.png --output_dir results/task2
```

### Main outputs

- Global histogram equalization result
- Local histogram equalization result
- Histogram / CDF plots
- Window-size comparison
- Summary statistics table

## Task 3: Monocular Depth Estimation

Files:

- `code/task3/train.py`
- `code/task3/test.py`
- `code/task3/foundation_eval.py`
- `code/task3/depth_model.py`
- `code/task3/scannet_dataset.py`
- `code/task3/metrics.py`

## Dataset Setup

Please download the ScanNet dataset separately.

You may place it under a local directory such as:

```text
code/task3/scannet/
```

or specify the dataset location through command-line arguments.

Make sure the split files (for example `scannetv2_train.txt` and `scannetv2_val.txt`) are also available locally.

## Baseline Training


```bash
python code/task3/train.py \
  --scannet_root path/to/scannet \
  --train_split_file path/to/scannetv2_train.txt \
  --output_dir results/task3/baseline \
  --epochs 32 \
  --max_train_samples 10000
```

## Baseline Evaluation


```bash
python code/task3/test.py \
  --scannet_root path/to/scannet \
  --split_file path/to/scannetv2_val.txt \
  --checkpoint checkpoints/baseline_best.pth \
  --save_json results/task3/baseline_eval.json \
  --vis_dir results/task3/baseline_vis
```

## Data Scale Experiments


```bash
python code/task3/train.py --scannet_root path/to/scannet --train_split_file path/to/scannetv2_train.txt --output_dir results/task3/16e_20k --epochs 16 --max_train_samples 20000

python code/task3/train.py --scannet_root path/to/scannet --train_split_file path/to/scannetv2_train.txt --output_dir results/task3/8e_40k --epochs 8 --max_train_samples 40000

python code/task3/train.py --scannet_root path/to/scannet --train_split_file path/to/scannetv2_train.txt --output_dir results/task3/4e_80k --epochs 4 --max_train_samples 80000

python code/task3/train.py --scannet_root path/to/scannet --train_split_file path/to/scannetv2_train.txt --output_dir results/task3/2e_160k --epochs 2 --max_train_samples 160000
```

## Foundation Model Evaluation

This project evaluates two external foundation models:

- ZoeDepth
- Depth Anything V2

These repositories are **not included** in this submission.

Please download them manually from GitHub and place them in the same directory as `foundation_eval.py`, for example:

```text
code/task3/ZoeDepth/
code/task3/Depth-Anything-V2/
```

The evaluation script uses local repository loading.

### ZoeDepth


```bash
git clone https://github.com/isl-org/ZoeDepth.git && cd ZoeDepth
pip install timm==0.6.12
python code/task3/foundation_eval.py \
  --scannet_root path/to/scannet \
  --split_file path/to/scannetv2_val.txt \
  --model zoedepth \
  --save_json results/task3/foundation_zoedepth.json
```

### Depth Anything V2


```bash
git clone https://github.com/DepthAnything/Depth-Anything-V2
cd Depth-Anything-V2
pip install -r requirements.txt
pip install -e .
python code/task3/foundation_eval.py \
  --scannet_root path/to/scannet \
  --split_file path/to/scannetv2_val.txt \
  --model depth_anything_v2 \
  --encoder vitl \
  --save_json results/task3/foundation_depth_anything_v2.json
```

## Checkpoints

All required trained checkpoints are stored in the `checkpoints/` directory. Please download them manually from https://cuhko365-my.sharepoint.com/:f:/g/personal/225040099_link_cuhk_edu_cn/IgD4mIOsf2pYSo2lEpTCEq_2AUmysX88-K41FC_wOW0yZM8?e=j46UBc


- `baseline_best.pth`
- `16e_20k_best.pth`
- `8e_40k_best.pth`
- `4e_80k_best.pth`
- `2e_160k_best.pth`


## Results

Generated figures, tables, logs, and evaluation JSON files are stored in the `results/` directory.


```text
results/
  task1/
  task2/
  task3/
```

## Notes

- Task 1 and Task 2 were implemented from scratch without using the corresponding high-level image processing APIs.
- Task 3 uses the provided baseline architecture and extends it with evaluation scripts for:
  - baseline testing
  - data-scale experiments
  - foundation model comparison
- Foundation model repositories are external dependencies and should be installed locally before running `foundation_eval.py`.

## Contact

This project is submitted as Assignment2 for the Image Processing and Computer Vision (CSC6051/MDS5112).

If any questions, please contact me 225040099@link.cuhk.edu.cn.