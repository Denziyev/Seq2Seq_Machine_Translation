from collections import Counter
from typing import Dict, Iterable, List, Optional

from config import (
    EOS_TOKEN,
    MAX_VOCAB_SIZE,
    MIN_FREQ,
    PAD_TOKEN,
    SOS_TOKEN,
    UNK_TOKEN,
)


class Vocabulary:
    def __init__(
        self,
        name: str = "vocab",
        min_freq: int = MIN_FREQ,
        max_size: Optional[int] = MAX_VOCAB_SIZE,
    ) -> None:
        self.name = name
        self.min_freq = min_freq
        self.max_size = max_size

        self.itos: List[str] = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
        self.stoi: Dict[str, int] = {tok: idx for idx, tok in enumerate(self.itos)}

        self.pad_idx = self.stoi[PAD_TOKEN]
        self.sos_idx = self.stoi[SOS_TOKEN]
        self.eos_idx = self.stoi[EOS_TOKEN]
        self.unk_idx = self.stoi[UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.itos)

    def build(self, sentences: Iterable[List[str]]) -> None:
        counter: Counter = Counter()
        for tokens in sentences:
            counter.update(tokens)

        specials = {PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN}
        added = 0
        limit = self.max_size - len(self.itos) if self.max_size else None

        for token, freq in counter.most_common():
            if token in specials:
                continue
            if freq < self.min_freq:
                break
            if limit is not None and added >= limit:
                break
            self.itos.append(token)
            added += 1

        self.stoi = {tok: idx for idx, tok in enumerate(self.itos)}

    def encode(self, tokens: List[str], add_sos: bool = True, add_eos: bool = True) -> List[int]:
        indices: List[int] = []
        if add_sos:
            indices.append(self.sos_idx)
        for token in tokens:
            indices.append(self.stoi.get(token, self.unk_idx))
        if add_eos:
            indices.append(self.eos_idx)
        return indices

    def decode(self, indices: Iterable[int], skip_special: bool = True) -> List[str]:
        special = {self.pad_idx, self.sos_idx, self.eos_idx}
        tokens: List[str] = []
        for idx in indices:
            if skip_special and idx in special:
                if idx == self.eos_idx:
                    break
                continue
            if 0 <= idx < len(self.itos):
                tokens.append(self.itos[idx])
            else:
                tokens.append(UNK_TOKEN)
        return tokens
