import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from config import (
    CGAN_CKPT, CLASS_NAMES, CVAE_CKPT, DEVICE,
    EMB_DIM, LATENT_DIM, NUM_CLASSES, WATERMARK_TEXT, Z_DIM,
)
from models import CondGenerator128, ConvCVAE

_MODEL_CACHE = {}

# lazy model loading, tensor-to-PIL conversion, applying the visible watermark

def load_model(model_name: str):
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    if model_name == "CVAE":
        if not CVAE_CKPT.exists():
            raise FileNotFoundError(f"CVAE checkpoint not found: {CVAE_CKPT}")
        model = ConvCVAE(num_classes=NUM_CLASSES, latent_dim=LATENT_DIM).to(DEVICE)
        model.load_state_dict(torch.load(CVAE_CKPT, map_location=DEVICE, weights_only=True))
    elif model_name == "cGAN":
        if not CGAN_CKPT.exists():
            raise FileNotFoundError(f"cGAN checkpoint not found: {CGAN_CKPT}")
        model = CondGenerator128(z_dim=Z_DIM, num_classes=NUM_CLASSES, emb_dim=EMB_DIM).to(DEVICE)
        ckpt = torch.load(CGAN_CKPT, map_location=DEVICE, weights_only=True)
        model.load_state_dict(ckpt["G"])
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model.eval()
    _MODEL_CACHE[model_name] = model
    return model


def _tensor_to_watermarked_pil(img_tensor: torch.Tensor) -> Image.Image:
    arr = (img_tensor.clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    img = Image.fromarray(arr).resize((256, 256), Image.BILINEAR)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 232, 256, 256], fill=(0, 0, 0))
    draw.text((8, 238), WATERMARK_TEXT, fill=(255, 255, 255))
    return img


def generate_images(model_name: str, class_name: str, n_images: int = 4, seed: int | None = None):
    model = load_model(model_name)
    cls_idx = CLASS_NAMES.index(class_name)

    if seed is not None and seed >= 0:
        torch.manual_seed(int(seed))

    with torch.no_grad():
        if model_name == "CVAE":
            z = torch.randn(n_images, LATENT_DIM, device=DEVICE)
            y = F.one_hot(
                torch.full((n_images,), cls_idx, dtype=torch.long, device=DEVICE),
                num_classes=NUM_CLASSES,
            ).float()
            tensors = model.decode(z, y)
        else:
            z = torch.randn(n_images, Z_DIM, device=DEVICE)
            y = torch.full((n_images,), cls_idx, dtype=torch.long, device=DEVICE)
            tensors = model(z, y) * 0.5 + 0.5

    return [_tensor_to_watermarked_pil(t) for t in tensors]