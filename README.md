# Generative image style transfer

Reference-guided artistic style transfer using COCO photographs and WikiArt paintings. The project contains two separate implementations:

| Implementation | Approach | Pretrained components |
| --- | --- | --- |
| [GAN](GAN_Based_implementation/style_transfer.py) | MUNIT-inspired content/style encoders, AdaIN generators and multiscale discriminators | None |
| [Transformer](Transformer_Based_implementation/README.md) | StyTr²-inspired patch encoders, content-to-style attention and image decoder | Frozen normalised VGG for training losses only |

## Repository layout

```text
GAN_Based_implementation/
    style_transfer.py
    outputs/training/              # GAN previews and local checkpoint
Transformer_Based_implementation/
    TRNST.py
    requirements.txt
    README.md
    results/                       # Recorded settings, summary and training graph
    weights/                       # Local VGG weights; ignored by Git
    runs/stytr2/                   # Best/latest checkpoints use LFS; other runtime files ignored
Related_material/                  # Assignment and reference papers
```

Datasets are stored locally and are not included in the repository. The two implementations use separate run directories and split manifests.

## Run the GAN

Install `torch`, `torchvision` and `Pillow` in your Python environment. Place COCO images under `GAN_Based_implementation/data/coco2014/coco2014/images/train2014` and WikiArt under `GAN_Based_implementation/data/wikiart`, or change the two dataset paths in the script.

```bash
python GAN_Based_implementation/style_transfer.py
```

The script trains or resumes from `GAN_Based_implementation/outputs/training/latest.pt`. Its default target is 20 epochs at 128 × 128, with batch size 1. It writes split manifests under the GAN folder's `splits/` directory. Preserve the original manifests when resuming an existing experiment.

## Run the transformer

See [Transformer setup, training and inference](Transformer_Based_implementation/README.md). The model supports `train`, `infer`, `info` and `test` commands. No GAN code is needed to run it.

## Large files and Git

The `.gitignore` excludes datasets, local run files, environments and caches, with exceptions for the transformer's `best.pt` and `latest.pt` checkpoints. The existing `.gitattributes` routes `.pt` files through Git LFS, including these two checkpoints. VGG weights (`.pth`) and the local split manifest remain excluded.

Install Git LFS before staging the checkpoints. After cloning, run `git lfs install` and `git lfs pull` to download the checkpoint contents if they were not fetched automatically. Existing GAN checkpoint tracking is unchanged. Training or reproducing the original split still requires the separate VGG weights and split manifest described in the transformer README.
