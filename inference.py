import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CHECKPOINT_DIR, DEVICE, MAX_DECODE_LENGTH, ensure_dirs
from data.tokenizer import detokenize, tokenize
from data.vocab import Vocabulary
from models.seq2seq import Seq2Seq
from training.evaluate import translate_sentence
from utils.visualization import plot_attention_heatmap


def load_vocab(itos: list) -> Vocabulary:
    vocab = Vocabulary()
    vocab.itos = list(itos)
    vocab.stoi = {tok: idx for idx, tok in enumerate(vocab.itos)}
    vocab.pad_idx = vocab.stoi["<pad>"]
    vocab.sos_idx = vocab.stoi["<sos>"]
    vocab.eos_idx = vocab.stoi["<eos>"]
    vocab.unk_idx = vocab.stoi["<unk>"]
    return vocab


def load_model(checkpoint_path: Path, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    src_vocab = load_vocab(ckpt["src_vocab"])
    tgt_vocab = load_vocab(ckpt["tgt_vocab"])

    model = Seq2Seq.build(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        embedding_dim=cfg["embedding_dim"],
        hidden_dim=cfg["hidden_dim"],
        enc_num_layers=cfg["enc_num_layers"],
        dec_num_layers=cfg["dec_num_layers"],
        rnn_type=cfg["rnn_type"],
        dropout=cfg["dropout"],
        pad_idx=src_vocab.pad_idx,
        device=device,
        use_attention=cfg["use_attention"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, src_vocab, tgt_vocab, ckpt.get("model_type", "unknown")


def translate(
    model: Seq2Seq,
    sentence: str,
    src_vocab: Vocabulary,
    tgt_vocab: Vocabulary,
    device: torch.device,
    show_attention: bool = False,
    plot_path: Path | None = None,
) -> str:
    tokens = tokenize(sentence)
    src_ids = torch.tensor([src_vocab.encode(tokens)], dtype=torch.long, device=device)
    pred_ids, attn = translate_sentence(
        model, src_ids, tgt_vocab.sos_idx, tgt_vocab.eos_idx, max_length=MAX_DECODE_LENGTH
    )
    hyp_tokens = tgt_vocab.decode(pred_ids)
    translation = detokenize(hyp_tokens)

    if show_attention and attn is not None and model.use_attention:
        src_tok = src_vocab.decode(src_ids[0].tolist(), skip_special=True)
        attn_matrix = attn[0, : len(hyp_tokens), : len(src_tok)]
        print(attn_matrix.cpu().numpy())
        if plot_path:
            plot_attention_heatmap(
                attn_matrix, src_tok, hyp_tokens, plot_path, title=sentence[:50]
            )

    return translation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--sentence", type=str, required=True)
    parser.add_argument("--show-attention", action="store_true")
    parser.add_argument("--save-attention-plot", type=str, default=None)
    args = parser.parse_args()

    ensure_dirs()
    device = DEVICE

    ckpt_path = Path(args.checkpoint) if args.checkpoint else CHECKPOINT_DIR / "best_attention.pt"
    if not ckpt_path.exists():
        ckpt_path = CHECKPOINT_DIR / "best_vanilla.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"No checkpoint in {CHECKPOINT_DIR}. Run: python training/train.py"
        )

    model, src_vocab, tgt_vocab, model_type = load_model(ckpt_path, device)
    print(f"Loaded {model_type} from {ckpt_path}")

    plot_path = Path(args.save_attention_plot) if args.save_attention_plot else None
    out = translate(
        model,
        args.sentence,
        src_vocab,
        tgt_vocab,
        device,
        show_attention=args.show_attention,
        plot_path=plot_path,
    )

    print(f"src: {args.sentence}")
    print(f"en:  {out}")


if __name__ == "__main__":
    main()
