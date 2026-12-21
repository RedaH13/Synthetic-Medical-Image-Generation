from pathlib import Path
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

CVAE_CKPT = RESULTS_DIR / "cvae" / "cvae_dermamnist_128.pt"
CGAN_CKPT = RESULTS_DIR / "cgan" / "cgan_dermamnist_128.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_SIZE = 128
LATENT_DIM = 64   # CVAE
Z_DIM = 100       # cGAN
EMB_DIM = 32      # cGAN

CLASS_NAMES = [
    "actinic_keratoses_and_intraepithelial_carcinoma",
    "basal_cell_carcinoma",
    "benign_keratosis-like_lesions",
    "dermatofibroma",
    "melanocytic_nevi",
    "melanoma",
    "vascular_lesions",
]
NUM_CLASSES = len(CLASS_NAMES)
WATERMARK_TEXT = "SYNTHÉTIQUE / IA"