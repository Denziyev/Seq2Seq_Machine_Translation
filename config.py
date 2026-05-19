import random
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
PLOT_DIR = PROJECT_ROOT / "plots"
ATTENTION_PLOT_DIR = PLOT_DIR / "attention"

SEED = 42

RNN_TYPE = "GRU"
EMBEDDING_DIM = 256
HIDDEN_DIM = 512
ENC_NUM_LAYERS = 1
DEC_NUM_LAYERS = 1
DROPOUT = 0.1
MODEL_TYPE = "attention"

SRC_LANG = "de"
TGT_LANG = "en"
MAX_SENTENCE_LENGTH = 15
MIN_FREQ = 2
MAX_VOCAB_SIZE = 10000
TRAIN_VAL_RATIO = 0.9

PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

BATCH_SIZE = 64
LEARNING_RATE = 1e-3
NUM_EPOCHS = 10
TEACHER_FORCING_RATIO = 0.5
CLIP_GRAD_NORM = 1.0

MAX_DECODE_LENGTH = 50

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dirs() -> None:
    for path in (DATA_DIR, CHECKPOINT_DIR, PLOT_DIR, ATTENTION_PLOT_DIR):
        path.mkdir(parents=True, exist_ok=True)
