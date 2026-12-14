# PIDG

The official implementation of the paper "PIDG: Intra- and Inter-Image Patch Interaction Learning on Dual Graphs for Fine-Grained Visual Classification".

## Dependencies

This is the list of the package versions required for our experiments.

```txt
python==3.10.20
torch==2.5.1
torchvision==0.20.1
timm==0.9.2
torch-geometric==2.8.0
omegaconf==2.3.1
thop==0.1.1
```

`pip install -r requirements.txt` installs these plus numpy, matplotlib, tensorboard and scipy
(scipy is only used by `data/dogs/make_lists.py`).

## Pretrained backbone

Download the Swin-B ImageNet-22k to 1k checkpoint and point `pretrain_path` in the config at it:

```txt
wget https://github.com/SwinTransformer/storage/releases/download/v1.0.8/swin_base_patch4_window7_224_22kto1k.pth
```

## Training

Main setting: K = 32 patches (`--top_patches`), GCNConv edge weights on the intra graph
(`--intra_adj gcn`), one block per graph (`--local_depth 1`), M = 4 cross-image neighbours
(`--inter_topk 4`) — all of these are the command-line defaults.

```txt
python ./train.py --name PIDG_CUB --config ./configs/CUB200.yaml --sample_classes 2 --sample_images 10 --img_size 224 --gpus 0
```
