import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import MAX_DECODE_LENGTH
from data.tokenizer import detokenize
from data.vocab import Vocabulary
from models.seq2seq import Seq2Seq
from training.loss import compute_loss
from utils.metrics import compute_bleu, tokens_to_sentence


@torch.no_grad()
def evaluate_loss(
    model: Seq2Seq,
    dataloader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for batch in dataloader:
        src = batch["src"].to(device)
        tgt = batch["tgt"].to(device)
        outputs, _ = model(src, tgt, teacher_forcing_ratio=0.0)
        total_loss += compute_loss(criterion, outputs, tgt[:, 1:]).item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def translate_sentence(
    model: Seq2Seq,
    src_ids: torch.Tensor,
    sos_idx: int,
    eos_idx: int,
    max_length: int = MAX_DECODE_LENGTH,
) -> Tuple[List[int], Optional[torch.Tensor]]:
    pred_ids, attentions = model.greedy_decode(
        src_ids, sos_idx=sos_idx, eos_idx=eos_idx, max_length=max_length
    )
    return pred_ids[0].tolist(), attentions if attentions.numel() > 0 else None


@torch.no_grad()
def evaluate_bleu(
    model: Seq2Seq,
    dataset,
    tgt_vocab: Vocabulary,
    device: torch.device,
    max_samples: Optional[int] = None,
) -> float:
    model.eval()
    hypotheses: List[str] = []
    references: List[str] = []

    indices = list(range(len(dataset)))
    if max_samples is not None:
        indices = indices[:max_samples]

    for idx in tqdm(indices, desc="BLEU", leave=False):
        item = dataset[idx]
        src = item["src"].unsqueeze(0).to(device)
        ref_tokens = tgt_vocab.decode(item["tgt"].tolist())
        pred_ids, _ = translate_sentence(
            model, src, tgt_vocab.sos_idx, tgt_vocab.eos_idx
        )
        hyp_tokens = tgt_vocab.decode(pred_ids)
        hypotheses.append(tokens_to_sentence(hyp_tokens))
        references.append(tokens_to_sentence(ref_tokens))

    return compute_bleu(hypotheses, references)


@torch.no_grad()
def print_translation_examples(
    model: Seq2Seq,
    dataset,
    src_vocab: Vocabulary,
    tgt_vocab: Vocabulary,
    device: torch.device,
    num_examples: int = 10,
    seed: int = 42,
) -> List[Dict]:
    model.eval()
    rng = random.Random(seed)
    indices = rng.sample(range(len(dataset)), min(num_examples, len(dataset)))

    examples_out: List[Dict] = []
    print("\nTranslation examples\n")

    for i, idx in enumerate(indices, start=1):
        item = dataset[idx]
        src = item["src"].unsqueeze(0).to(device)
        src_tokens = src_vocab.decode(item["src"].tolist(), skip_special=True)
        ref_tokens = tgt_vocab.decode(item["tgt"].tolist())
        pred_ids, attn = translate_sentence(
            model, src, tgt_vocab.sos_idx, tgt_vocab.eos_idx
        )
        hyp_tokens = tgt_vocab.decode(pred_ids)

        print(f"[{i}] src: {detokenize(src_tokens)}")
        print(f"    hyp: {detokenize(hyp_tokens)}")
        print(f"    ref: {detokenize(ref_tokens)}")

        ex: Dict = {
            "src": detokenize(src_tokens),
            "hyp": detokenize(hyp_tokens),
            "ref": detokenize(ref_tokens),
            "src_tokens": src_tokens,
            "hyp_tokens": hyp_tokens,
            "ref_tokens": ref_tokens,
        }
        if attn is not None and model.use_attention:
            hyp_out = hyp_tokens
            ex["attention"] = attn[0, : len(hyp_out), : len(src_tokens)].cpu()
            ex["tgt_tokens"] = hyp_out
        examples_out.append(ex)

    print()
    return examples_out


def collect_attention_examples(examples: List[Dict], num_plots: int = 3) -> List[Dict]:
    return [
        {
            "attention": ex["attention"],
            "src_tokens": ex["src_tokens"],
            "tgt_tokens": ex["tgt_tokens"],
            "title": ex["src"][:40],
        }
        for ex in examples
        if "attention" in ex
    ][:num_plots]
