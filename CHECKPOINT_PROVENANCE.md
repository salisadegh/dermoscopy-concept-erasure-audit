# Model checkpoint / weight provenance

All models are used frozen (no fine-tuning), loaded as follows.

| Model | Source | Identifier | License |
|---|---|---|---|
| ResNet50 | `timm` | `resnet50.a1_in1k` (ImageNet-pretrained) | Apache-2.0 (timm) |
| DINOv2-base | Hugging Face | `facebook/dinov2-base` | Apache-2.0 |
| MONET | Hugging Face | `suinleelab/monet` | see repo |
| EfficientNet-B3 | `timm` | `efficientnet_b3.ra2_in1k` | Apache-2.0 (timm) |
| ConvNeXt-Tiny | `timm` | `convnext_tiny.fb_in22k_ft_in1k` | Apache-2.0 (timm) |
| ViT-B/16 | `timm` | `vit_base_patch16_224.augreg_in21k` | Apache-2.0 (timm) |
| CLIP-ViT-B/32 | Hugging Face | `openai/clip-vit-base-patch32` (image encoder only) | MIT |
| PanDerm_Base | third-party HF re-upload | `praveenprkollam/PanDerm-Weights`, file `panderm_bb_data6_checkpoint-499.pth` | CC-BY-NC-ND 4.0 |

## PanDerm checkpoint identity (flagged explicitly)

The official PanDerm checkpoint is distributed via Google Drive, which was unreachable
from this project's compute environment. We obtained a file with the identical official
filename from a non-gated third-party Hugging Face re-upload. This establishes filename
match and architectural compatibility (the checkpoint loads with zero unexpected keys
against the official PanDerm model-definition code) but NOT independently-verified exact
weight identity with the official release, because the official PanDerm GitHub repository
(github.com/SiyuanYan1/PanDerm) publishes no SHA-256 or other checksum for its released
checkpoints.

**SHA-256 of the checkpoint file used in this paper**
(`panderm_bb_data6_checkpoint-499.pth`, 343,298,382 bytes):

```
be1e0fb108b3bc58721cb5195f136c948160799438f222acf1fd142230ac1ff1
```

Anyone obtaining an official copy of this checkpoint directly from the PanDerm authors
can hash it and compare against the digest above to confirm (or refute) that the file
used in this paper is identical to the official release.

We also note an open, unanswered GitHub issue on the official PanDerm repository
(issue #17, "HAM10000 overlap in the released PanDerm-Base checkpoint", opened
3 Nov 2026 by a third party) asking the same pretraining-overlap question of this
specific checkpoint file. As of this paper's submission, the issue has received no
maintainer response. Our own contamination-risk assessment for PanDerm (see manuscript,
Methods / model-coverage discussion) is based on the pretraining data sources named in
the model's primary publication (Yan et al., Nature Medicine, 2025), not on an
independent audit of this checkpoint file's actual weights, which neither we nor (to
our knowledge) anyone else has been able to perform without an official checksum.
