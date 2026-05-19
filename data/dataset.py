import gzip
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

from config import DATA_DIR, MAX_SENTENCE_LENGTH, TRAIN_VAL_RATIO
from data.tokenizer import tokenize
from data.vocab import Vocabulary

MULTI30K_BASE = (
    "https://raw.githubusercontent.com/multi30k/dataset/master/data/task1/raw"
)


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    print(f"Downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)


def _read_gz(path: Path) -> List[str]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [line.strip() for line in f]


def download_multi30k(data_dir: Path = DATA_DIR) -> Dict[str, Tuple[Path, Path]]:
    file_map = {
        "train": ("train.de.gz", "train.en.gz"),
        "val": ("val.de.gz", "val.en.gz"),
        "test": ("test_2016_flickr.de.gz", "test_2016_flickr.en.gz"),
    }
    paths: Dict[str, Tuple[Path, Path]] = {}
    for split, (de_name, en_name) in file_map.items():
        de_path = data_dir / de_name
        en_path = data_dir / en_name
        _download_file(f"{MULTI30K_BASE}/{de_name}", de_path)
        _download_file(f"{MULTI30K_BASE}/{en_name}", en_path)
        paths[split] = (de_path, en_path)
    return paths


def load_parallel_sentences(
    de_path: Path, en_path: Path, max_length: int = MAX_SENTENCE_LENGTH
) -> List[Tuple[List[str], List[str]]]:
    de_lines = _read_gz(de_path)
    en_lines = _read_gz(en_path)
    assert len(de_lines) == len(en_lines)

    pairs: List[Tuple[List[str], List[str]]] = []
    for de_text, en_text in zip(de_lines, en_lines):
        src_tokens = tokenize(de_text)
        tgt_tokens = tokenize(en_text)
        if 0 < len(src_tokens) <= max_length and 0 < len(tgt_tokens) <= max_length:
            pairs.append((src_tokens, tgt_tokens))
    return pairs


class TranslationDataset(Dataset):
    def __init__(
        self,
        pairs: List[Tuple[List[str], List[str]]],
        src_vocab: Vocabulary,
        tgt_vocab: Vocabulary,
    ) -> None:
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        src_tokens, tgt_tokens = self.pairs[idx]
        src_ids = torch.tensor(self.src_vocab.encode(src_tokens), dtype=torch.long)
        tgt_ids = torch.tensor(self.tgt_vocab.encode(tgt_tokens), dtype=torch.long)
        return {"src": src_ids, "tgt": tgt_ids}


def build_vocabularies(
    train_pairs: List[Tuple[List[str], List[str]]],
) -> Tuple[Vocabulary, Vocabulary]:
    src_vocab = Vocabulary(name="de")
    tgt_vocab = Vocabulary(name="en")
    src_vocab.build([p[0] for p in train_pairs])
    tgt_vocab.build([p[1] for p in train_pairs])
    return src_vocab, tgt_vocab


def prepare_datasets(
    data_dir: Optional[Path] = None,
    max_length: int = MAX_SENTENCE_LENGTH,
) -> Tuple[TranslationDataset, TranslationDataset, TranslationDataset, Vocabulary, Vocabulary]:
    data_dir = data_dir or DATA_DIR
    paths = download_multi30k(data_dir)

    train_pairs = load_parallel_sentences(*paths["train"], max_length)
    val_pairs_official = load_parallel_sentences(*paths["val"], max_length)
    test_pairs = load_parallel_sentences(*paths["test"], max_length)

    split_idx = int(len(train_pairs) * TRAIN_VAL_RATIO)
    train_split = train_pairs[:split_idx]
    val_split = train_pairs[split_idx:] + val_pairs_official

    src_vocab, tgt_vocab = build_vocabularies(train_split)

    train_ds = TranslationDataset(train_split, src_vocab, tgt_vocab)
    val_ds = TranslationDataset(val_split, src_vocab, tgt_vocab)
    test_ds = TranslationDataset(test_pairs, src_vocab, tgt_vocab)

    print(
        f"Dataset sizes - train: {len(train_ds)}, val: {len(val_ds)}, "
        f"test: {len(test_ds)} | src vocab: {len(src_vocab)}, tgt vocab: {len(tgt_vocab)}"
    )
    return train_ds, val_ds, test_ds, src_vocab, tgt_vocab
