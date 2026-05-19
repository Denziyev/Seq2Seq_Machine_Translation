from typing import Dict, List

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


def collate_fn(batch: List[Dict[str, torch.Tensor]], pad_idx: int) -> Dict[str, torch.Tensor]:
    src_seqs = [item["src"] for item in batch]
    tgt_seqs = [item["tgt"] for item in batch]

    return {
        "src": pad_sequence(src_seqs, batch_first=True, padding_value=pad_idx),
        "tgt": pad_sequence(tgt_seqs, batch_first=True, padding_value=pad_idx),
        "src_lengths": torch.tensor([len(s) for s in src_seqs], dtype=torch.long),
        "tgt_lengths": torch.tensor([len(t) for t in tgt_seqs], dtype=torch.long),
    }


def create_dataloader(
    dataset: Dataset,
    batch_size: int,
    pad_idx: int,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=lambda batch: collate_fn(batch, pad_idx),
        pin_memory=torch.cuda.is_available(),
    )
