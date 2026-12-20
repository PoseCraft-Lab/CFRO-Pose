# CFRO-Pose: Channel-Constrained Static–Dynamic Feature Extraction and Multi-Order Topology Fusion for Monocular 3D Human Pose Estimation

This is the official PyTorch implementation of the paper:

> **Channel-Constrained Static–Dynamic Feature Extraction and Multi-Order Topology Fusion for Monocular 3D Human Pose Estimation**  
> *Under Review*

<p align="center"><img src="figure/pipeline.png" width="90%" alt="Overall Framework" /></p>

## Installation

CFRO-Pose is tested on Ubuntu with PyTorch and Python 3.9 on an NVIDIA GeForce RTX 4090D GPU.

- Create a conda environment: `conda create -n cfro-pose python=3.9`
- Install PyTorch and Torchvision following the [official instructions](https://pytorch.org/)
- `pip install -r requirements.txt`

## Dataset setup

Please download the datasets from [Human3.6M](http://vision.imar.ro/human3.6m/) and [MPI-INF-3DHP](https://vcai.mpi-inf.mpg.de/3dhp-dataset/), and follow [VideoPose3D](https://github.com/facebookresearch/VideoPose3D) and [GraphMLP](https://github.com/Vegetebird/GraphMLP) to prepare the preprocessed `.npz` files under `./dataset`:

```bash
${POSE_ROOT}/
|-- dataset
|   |-- data_3d_h36m.npz
|   |-- data_2d_h36m_gt.npz
|   |-- data_2d_h36m_cpn_ft_h36m_dbb.npz
|   |-- data_3d_3dhp.npz
|   |-- data_2d_3dhp_gt.npz
```

## Download pretrained model

Pretrained checkpoints are available in [Releases](https://github.com/PoseCraft-Lab/CFRO-Pose/releases). Download and place them under `./checkpoint`:

```bash
${POSE_ROOT}/
|-- checkpoint
|   |-- cpn_backbone_4881
|   |   |-- model_12_4881.pth
|   |-- cpn_cipr_4764
|   |   |-- model_3_4764.pth
|   |   |-- refine_3_4764.pth
|   |-- gt_backbone_3472
|   |   |-- model_3_3472.pth
|   |-- gt_cipr_3387
|   |   |-- model_3_3387.pth
|   |   |-- refine_3_3387.pth
```

## Test the model

To evaluate on Human3.6M with CPN 2D inputs:

```bash
# Backbone only
python main.py --test --dataset h36m --keypoints cpn_ft_h36m_dbb \
  --channel 512 --d_hid 1024 --cfro_channels 16 --dropout 0.1 \
  --previous_dir checkpoint/cpn_backbone_4881

# Full model with CIPR
python main.py --test --dataset h36m --keypoints cpn_ft_h36m_dbb \
  --channel 512 --d_hid 1024 --cfro_channels 16 --dropout 0.1 \
  --refine --refine_reload --previous_dir checkpoint/cpn_cipr_4764
```

To evaluate on Human3.6M with ground-truth 2D inputs:

```bash
# Backbone only
python main.py --test --dataset h36m --keypoints gt \
  --channel 256 --d_hid 512 --cfro_channels 64 --dropout 0.25 \
  --previous_dir checkpoint/gt_backbone_3472

# Full model with CIPR
python main.py --test --dataset h36m --keypoints gt \
  --channel 256 --d_hid 512 --cfro_channels 64 --dropout 0.25 \
  --refine --refine_reload --previous_dir checkpoint/gt_cipr_3387
```

To run cross-dataset evaluation on MPI-INF-3DHP (using the Human3.6M GT-trained backbone):

```bash
python main.py --test --dataset 3dhp --keypoints gt \
  --channel 256 --d_hid 512 --cfro_channels 64 --dropout 0.25 \
  --previous_dir checkpoint/gt_backbone_3472
```

Here we report the parameters, FLOPs, and main evaluation results:

| Dataset (2D Input) | Model | Params (M) | FLOPs (G) | MPJPE (mm) ↓ | P-MPJPE (mm) ↓ | PCK (%) ↑ | AUC (%) ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Human3.6M (CPN) | Ours (Backbone) | 7.11 | 0.25 | 48.8 | 38.4 | - | - |
| Human3.6M (CPN) | Ours + CIPR | - | - | **47.6** | **38.3** | - | - |
| Human3.6M (GT) | Ours (Backbone) | - | - | 34.7 | - | - | - |
| Human3.6M (GT) | Ours + CIPR | - | - | **33.9** | - | - | - |
| MPI-INF-3DHP (Cross-dataset) | Ours (Backbone) | - | - | - | - | **86.6** | **54.6** |

## Train the model

To train on Human3.6M with CPN 2D inputs:

```bash
# Stage 1: train backbone from scratch (20 epochs)
python main.py --dataset h36m --keypoints cpn_ft_h36m_dbb \
  --channel 512 --d_hid 1024 --cfro_channels 16 --dropout 0.1 \
  --nepoch 20 --batch_size 256 --lr 1e-3

# Stage 2: joint optimization with CIPR
python main.py --dataset h36m --keypoints cpn_ft_h36m_dbb \
  --channel 512 --d_hid 1024 --cfro_channels 16 --dropout 0.1 \
  --nepoch 20 --batch_size 256 --lr 1e-5 --lr_refine 1e-4 \
  --refine --previous_dir [path_to_stage1_checkpoint]
```

To train on Human3.6M with ground-truth 2D inputs:

```bash
# Stage 1: train backbone from scratch (30 epochs)
python main.py --dataset h36m --keypoints gt \
  --channel 256 --d_hid 512 --cfro_channels 64 --dropout 0.25 \
  --nepoch 30 --batch_size 256 --lr 1e-3

# Stage 2: joint optimization with CIPR
python main.py --dataset h36m --keypoints gt \
  --channel 256 --d_hid 512 --cfro_channels 64 --dropout 0.25 \
  --nepoch 15 --batch_size 256 --lr 1e-5 --lr_refine 1e-4 \
  --refine --previous_dir [path_to_stage1_checkpoint]
```

Ablation variants can be trained by specifying `--variant` (`wo_cfro`, `first_order`, `static_only`, `dynamic_only`, `full_channel`, `ours`).

## Demo

First, download the YOLOv3 and HRNet pretrained weights following [GraphMLP](https://github.com/Vegetebird/GraphMLP) and place them under `./demo/lib/checkpoint` (see `demo/lib/checkpoint/README.md`).

Then run single-image 3D pose inference:

```bash
python demo/image_demo.py \
  --image demo/image/test.jpg \
  --checkpoint checkpoint/gt_backbone_3472/model_3_3472.pth \
  --output_dir demo/image
```

## Citation

Citation information will be updated upon publication.

## Acknowledgement

Our code is built upon the following repositories. We thank the authors for releasing their codes.

- [GraphMLP](https://github.com/Vegetebird/GraphMLP)
- [ST-GCN](https://github.com/vanoracai/Exploiting-Spatial-temporal-Relationships-for-3D-Pose-Estimation-via-Graph-Convolutional-Networks)
- [MHFormer](https://github.com/Vegetebird/MHFormer)
- [VideoPose3D](https://github.com/facebookresearch/VideoPose3D)

## License

This project is licensed under the terms of the MIT license.
