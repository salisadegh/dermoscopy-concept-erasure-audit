"""Stage 0. Frozen image embeddings for one encoder and one cohort.

    python 00_extract_embeddings.py <encoder> <cohort> [--limit N] [--out PATH]

encoder  resnet50 | efficientnet | convnext | vit | clip | dinov2 | monet | panderm
cohort   isic        development images (ISIC Archive 256-pixel thumbnails)
         ham         HAM10000, one image per lesion, images as distributed (600 x 450 pixels)
         ham_thumb   the same HAM10000 images as ISIC Archive 256-pixel thumbnails
         ph2         PH2 (768 x 560 pixel bitmaps)

Every encoder is used frozen with a fixed evaluation preprocessing:
  timm models       resize of the shorter side (bicubic), centre crop and normalisation as listed in TIMM below.
                    These are the evaluation settings of the timm model configurations at the training
                    resolution; they are written out here because the default crop fraction of
                    efficientnet_b3.ra2_in1k differs between timm releases (0.875 here)
  CLIP and MONET    CLIPImageProcessor of the checkpoint; embedding = projected image feature
  DINOv2            AutoImageProcessor of the checkpoint; embedding = CLS token of the last layer
  PanDerm           resize 256, centre crop 224, normalisation constants of the PanDerm repository;
                    embedding = forward_features of the ViT-B/16 backbone
Model weights are read from the Hugging Face cache (set HF_HOME); PanDerm additionally needs the
official model definition on the Python path (PANDERM_REPO) and the checkpoint file (PANDERM_CKPT).
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

import common as C

BATCH = 32
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
HALF = (0.5, 0.5, 0.5)
# encoder key -> (timm model, shorter side after resizing, centre crop, mean, standard deviation)
TIMM = {
    "resnet50": ("resnet50.a1_in1k", 235, 224, IMAGENET_MEAN, IMAGENET_STD),
    "efficientnet": ("efficientnet_b3.ra2_in1k", 329, 288, IMAGENET_MEAN, IMAGENET_STD),
    "convnext": ("convnext_tiny.fb_in22k_ft_in1k", 256, 224, IMAGENET_MEAN, IMAGENET_STD),
    "vit": ("vit_base_patch16_224.augreg_in21k", 248, 224, HALF, HALF),
}
CLIP = {"clip": "openai/clip-vit-base-patch32", "monet": "suinleelab/monet"}
DINOV2 = "facebook/dinov2-base"


def cohort_paths(cohort):
    emb = C.DATA / "embeddings"
    emb.mkdir(parents=True, exist_ok=True)
    if cohort == "isic":
        ids = pd.read_csv(C.DATA / "isic2019" / "development_metadata.csv")["image"].values
        return ids, [C.DATA / "isic2019" / "thumbnails" / f"{i}.jpg" for i in ids], emb / "isic_{key}.npy"
    if cohort in ("ham", "ham_thumb"):
        ids = pd.read_csv(C.DATA / "ham10000" / "ham10000_one_per_lesion.csv")["image_id"].values
        folder, stem = ("images_full", "ham") if cohort == "ham" else ("thumbnails", "ham_thumb")
        return ids, [C.DATA / "ham10000" / folder / f"{i}.jpg" for i in ids], emb / (stem + "_{key}.npy")
    if cohort == "ph2":
        ids = pd.read_csv(C.DATA / "ph2" / "ph2_metadata.csv")["image"].values
        return ids, [C.DATA / "ph2" / "images" / f"{i}.bmp" for i in ids], emb / "ph2_{key}.npy"
    raise SystemExit(f"unknown cohort {cohort}")


def pad_square(im):
    """Pad an image to a square with the median colour of its border pixels (aspect ratio kept)."""
    im = im.convert("RGB")
    w, h = im.size
    side = max(w, h)
    arr = np.asarray(im)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    out = Image.new("RGB", (side, side), tuple(int(v) for v in np.median(border, axis=0)))
    out.paste(im, ((side - w) // 2, (side - h) // 2))
    return out


def build(key, no_crop=False):
    """Return a function mapping a list of PIL images to a (batch, dim) tensor.  With no_crop the
    whole image is padded to a square (median border colour) and resized to the encoder's input
    size, instead of being resized on its shorter side and centre-cropped."""
    run = _build(key, no_crop)
    return (lambda imgs: run([pad_square(im) for im in imgs])) if no_crop else run


def _build(key, no_crop=False):
    if key in TIMM:
        import timm
        from huggingface_hub import hf_hub_download
        from torchvision import transforms
        name, resize, crop, mean, std = TIMM[key]
        weights = hf_hub_download("timm/" + name, "model.safetensors")
        model = timm.create_model(name, pretrained=True, num_classes=0,
                                  pretrained_cfg_overlay=dict(file=weights, custom_load=False)).eval()
        geometry = ([transforms.Resize((crop, crop), interpolation=transforms.InterpolationMode.BICUBIC)] if no_crop else
                    [transforms.Resize(resize, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(crop)])
        tfm = transforms.Compose(geometry + [transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
        return lambda imgs: model(torch.stack([tfm(im) for im in imgs]))
    if key in CLIP:
        from transformers import CLIPImageProcessor, CLIPModel
        model = CLIPModel.from_pretrained(CLIP[key]).eval()
        proc = CLIPImageProcessor.from_pretrained(CLIP[key])

        def run(imgs):
            if no_crop:
                imgs = [im.resize((224, 224), Image.BICUBIC) for im in imgs]
            out = model.get_image_features(**proc(images=imgs, return_tensors="pt"))
            return out if torch.is_tensor(out) else out.pooler_output
        return run
    if key == "dinov2":
        from transformers import AutoImageProcessor, AutoModel
        model = AutoModel.from_pretrained(DINOV2).eval()
        proc = AutoImageProcessor.from_pretrained(DINOV2)
        if no_crop:
            return lambda imgs: model(**proc(images=[im.resize((224, 224), Image.BICUBIC) for im in imgs], do_resize=False,
                                             do_center_crop=False, return_tensors="pt")).last_hidden_state[:, 0, :]
        return lambda imgs: model(**proc(images=imgs, return_tensors="pt")).last_hidden_state[:, 0, :]
    if key == "panderm":
        from torchvision import transforms
        sys.path.insert(0, os.path.join(os.environ["PANDERM_REPO"], "classification"))
        from models.modeling_finetune import panderm_base_patch16_224
        state = torch.load(os.environ["PANDERM_CKPT"], map_location="cpu", weights_only=True)
        model = panderm_base_patch16_224()
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected and set(missing) <= {"head.weight", "head.bias"}
        model.head = torch.nn.Identity()
        model.eval()
        geometry = [transforms.Resize((224, 224))] if no_crop else [transforms.Resize(256), transforms.CenterCrop(224)]
        tfm = transforms.Compose(geometry + [
            transforms.ToTensor(), transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.228, 0.224, 0.225)),
        ])
        return lambda imgs: model.forward_features(torch.stack([tfm(im) for im in imgs]), is_train=False)
    raise SystemExit(f"unknown encoder {key}")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("encoder")
    ap.add_argument("cohort")
    ap.add_argument("--limit", type=int, default=None, help="embed only the first N images")
    ap.add_argument("--out", default=None, help="output file (default: the cohort's embedding file)")
    ap.add_argument("--no-crop", action="store_true", help="resize the whole image instead of centre-cropping it")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))

    ids, paths, out_tpl = cohort_paths(args.cohort)
    out = args.out or str(out_tpl).format(key=args.encoder + ("_nocrop" if args.no_crop else ""))
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; remove it to recompute")
    if args.limit:
        paths = paths[:args.limit]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"{len(missing)} image files are missing, e.g. {missing[0]}")

    run = build(args.encoder, args.no_crop)
    parts_dir = out + ".parts"
    os.makedirs(parts_dir, exist_ok=True)
    n_batches = (len(paths) + BATCH - 1) // BATCH
    t0 = time.time()
    for b in range(n_batches):
        part = os.path.join(parts_dir, f"{b:05d}.npy")
        if os.path.exists(part):
            continue
        imgs = [Image.open(p).convert("RGB") for p in paths[b * BATCH:(b + 1) * BATCH]]
        np.save(part, run(imgs).cpu().numpy().astype(np.float32))
        if b % 20 == 0:
            print(f"[{args.encoder}/{args.cohort}] batch {b + 1}/{n_batches} ({time.time() - t0:.0f}s)", flush=True)
    emb = np.concatenate([np.load(os.path.join(parts_dir, f"{b:05d}.npy")) for b in range(n_batches)])
    assert emb.shape[0] == len(paths) and np.isfinite(emb).all()
    np.save(out, emb)
    for b in range(n_batches):
        os.remove(os.path.join(parts_dir, f"{b:05d}.npy"))
    os.rmdir(parts_dir)
    print(f"[{args.encoder}/{args.cohort}] saved {out} {emb.shape} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
