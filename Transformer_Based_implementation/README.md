# Transformer based style transfer

This is the compact StyTr²-inspired implementation used for the transformer experiment. `TRNST.py` contains the model, dataset loading, losses, training, checkpoint handling and inference. It is independent of the GAN implementation.

The generator uses separate content/style transformer encoders and cross-attention, with content supplying queries and style supplying keys and values. The compact configuration has 17,534,343 trainable parameters (width 360, eight heads, three layers, feed-forward width 1,440). The generator starts from random weights; a frozen pretrained normalised VGG supplies training losses. VGG is not needed for checkpoint inference.

## Setup

Run the following from this folder, using Python 3.10 or later:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python TRNST.py info
python TRNST.py test
```

The recorded training environment used Python 3.12, PyTorch 2.7.1 with CUDA 12.8, and torchvision 0.22.1. The dependency file lists direct dependencies rather than reproducing server-specific CUDA package URLs. Use a matching PyTorch/torchvision pair appropriate to your device.

## Local files

```text
weights/vgg_normalised.pth           # Required for training and perceptual validation
runs/stytr2/checkpoints/best.pt       # Lowest recorded validation objective
runs/stytr2/checkpoints/latest.pt     # Most recent state, including optimiser
runs/stytr2/splits.json               # Original training/validation membership
results/settings.json               # Recorded run settings; reference, not a CLI config
results/training_summary.json       # Recorded validation measurements and timing
results/training_progress.png       # Training graph
```

The best and latest checkpoints are included through Git LFS. After cloning, run `git lfs install` and `git lfs pull` to retrieve their contents if needed. VGG weights, the split manifest and other runtime files remain local and ignored; supply those separately when training or reproducing the original validation split. Training from scratch needs the original `vgg_normalised.pth` used by StyTr²; a torchvision VGG checkpoint is not a drop-in replacement. Model checkpoints alone are sufficient for inference.

## Generate an image

```bash
python TRNST.py infer \
  --checkpoint runs/stytr2/checkpoints/best.pt \
  --content /path/to/photo.jpg \
  --style /path/to/painting.jpg \
  --output outputs/stylized.png \
  --size 256
```

Device selection is automatic; `--device cpu`, `--device cuda` or `--device mps` can override it. Inference resizes inputs to a square and clamps saved output to [0, 1]. Image size must be divisible by eight. Use `latest.pt` instead to inspect the final training state.

## Train a new model

Point `--content_dir` at COCO's **image** `train2014` folder and `--style_dir` at the WikiArt folder containing style subfolders. The datasets do not need to be moved here.

```bash
python TRNST.py train \
  --content_dir /path/to/train2014 \
  --style_dir /path/to/wikiart \
  --vgg weights/vgg_normalised.pth \
  --output_dir runs/new_experiment \
  --batch_size 1 --image_size 256 --resize_size 512 \
  --workers 4 --grad_clip 1 --max_steps 160000
```

A new output directory creates a new 95/5 split with seed 42. Images are resized to 512 × 512 and randomly cropped to 256 × 256 for training; validation uses centre crops. CUDA mixed precision is enabled by default. For a quick setup check, use `--workers 0 --max_steps 1` in a separate output directory. This is not a trained model.

## Resume the recorded model

```bash
python TRNST.py train \
  --content_dir /path/to/train2014 \
  --style_dir /path/to/wikiart \
  --vgg weights/vgg_normalised.pth \
  --output_dir runs/stytr2 \
  --resume runs/stytr2/checkpoints/latest.pt \
  --batch_size 1 --image_size 256 --resize_size 512 \
  --workers 4 --grad_clip 1 --max_steps 10000000 --max_hours 8
```

Keep the original `runs/stytr2/splits.json` and the same relative dataset filenames. The total step target must exceed the checkpoint's step. `--max_hours` limits the current invocation. Architecture settings are stored in checkpoints; the compact defaults match the supplied run.

## Losses and validation

The weighted training/validation objective is:

```text
7 × content + 10 × style + 70 × pixel identity + feature identity
```

Content compares normalised VGG features. Style compares channel means and standard deviations. Identity terms encourage reconstruction when the same image supplies content and style. The script validates on 32 fixed held-out pairs every 1,000 steps, writing `validation.csv`, previews and the best checkpoint. There is no standalone `eval` command or separate test partition in this script. Repeated validation is not an independent test benchmark.

## Recorded results

| Checkpoint | Step | Weighted validation loss | Active training hours |
| --- | ---: | ---: | ---: |
| Best | 3,309,000 | 30.4468 | 47.77 |
| Latest | 3,505,146 | 31.1532 | 50.66 |

These results are from the later continuation, not the earlier 1,084,000-step run. Training used an NVIDIA RTX 5070 Ti. Timing includes validation and checkpoint overhead but excludes offline pauses and startup; the earliest timing segment was recovered from console records. A lower validation objective does not guarantee a better-looking output. Visual inspection of the later outputs found fine striping in some examples.

![Recorded transformer training progress](results/training_progress.png)

## References

Deng et al., *StyTr²: Image Style Transfer with Transformers*, CVPR 2022. The paper is included in the repository's `Related_material` folder. This is a compact adaptation, not a reproduction of its published benchmark.
