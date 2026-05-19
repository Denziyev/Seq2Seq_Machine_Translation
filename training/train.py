import argparse
import subprocess
import sys
from pathlib import Path

import torch
from torch.optim import Adam
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    ATTENTION_PLOT_DIR,
    BATCH_SIZE,
    CHECKPOINT_DIR,
    CLIP_GRAD_NORM,
    DEC_NUM_LAYERS,
    DEVICE,
    DROPOUT,
    EMBEDDING_DIM,
    ENC_NUM_LAYERS,
    HIDDEN_DIM,
    LEARNING_RATE,
    MODEL_TYPE,
    NUM_EPOCHS,
    PLOT_DIR,
    RNN_TYPE,
    SEED,
    TEACHER_FORCING_RATIO,
    ensure_dirs,
    set_seed,
)
from data.dataset import prepare_datasets
from data.vocab import Vocabulary
from models.seq2seq import Seq2Seq
from training.evaluate import (
    collect_attention_examples,
    evaluate_bleu,
    evaluate_loss,
    print_translation_examples,
)
from training.loss import compute_loss, create_loss_fn
from utils.data_utils import create_dataloader
from utils.visualization import plot_loss_curves, plot_multiple_attention_examples


def save_checkpoint(
    path: Path,
    model: Seq2Seq,
    src_vocab: Vocabulary,
    tgt_vocab: Vocabulary,
    epoch: int,
    val_loss: float,
    model_type: str,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "src_vocab": src_vocab.itos,
            "tgt_vocab": tgt_vocab.itos,
            "val_loss": val_loss,
            "model_type": model_type,
            "config": {
                "embedding_dim": EMBEDDING_DIM,
                "hidden_dim": HIDDEN_DIM,
                "enc_num_layers": ENC_NUM_LAYERS,
                "dec_num_layers": DEC_NUM_LAYERS,
                "rnn_type": RNN_TYPE,
                "dropout": DROPOUT,
                "use_attention": model.use_attention,
            },
        },
        path,
    )
    print(f"Checkpoint saved: {path}")


def train_one_epoch(
    model: Seq2Seq,
    dataloader,
    optimizer: torch.optim.Optimizer,
    criterion,
    device: torch.device,
    teacher_forcing_ratio: float,
    clip_norm: float,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in tqdm(dataloader, desc="Train", leave=False):
        src = batch["src"].to(device)
        tgt = batch["tgt"].to(device)

        optimizer.zero_grad()
        outputs, _ = model(src, tgt, teacher_forcing_ratio=teacher_forcing_ratio)
        loss = compute_loss(criterion, outputs, tgt[:, 1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-type", choices=("vanilla", "attention"), default=MODEL_TYPE)
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--train-both", action="store_true")
    args = parser.parse_args()

    if args.train_both:
        for mt in ("vanilla", "attention"):
            cmd = [sys.executable, __file__, "--model-type", mt]
            if args.quick:
                cmd.append("--quick")
            if args.epochs != NUM_EPOCHS:
                cmd.extend(["--epochs", str(args.epochs)])
            if args.batch_size != BATCH_SIZE:
                cmd.extend(["--batch-size", str(args.batch_size)])
            if args.lr != LEARNING_RATE:
                cmd.extend(["--lr", str(args.lr)])
            print(f"\nTraining: {mt}\n")
            subprocess.run(cmd, check=True)
        return

    set_seed(SEED)
    ensure_dirs()

    use_attention = args.model_type == "attention"
    device = DEVICE
    print(f"Device: {device} | Model: {args.model_type}")

    train_ds, val_ds, test_ds, src_vocab, tgt_vocab = prepare_datasets()
    pad_idx = src_vocab.pad_idx

    train_loader = create_dataloader(train_ds, args.batch_size, pad_idx, shuffle=True)
    val_loader = create_dataloader(val_ds, args.batch_size, pad_idx, shuffle=False)
    test_loader = create_dataloader(test_ds, args.batch_size, pad_idx, shuffle=False)

    model = Seq2Seq.build(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        enc_num_layers=ENC_NUM_LAYERS,
        dec_num_layers=DEC_NUM_LAYERS,
        rnn_type=RNN_TYPE,
        dropout=DROPOUT,
        pad_idx=pad_idx,
        device=device,
        use_attention=use_attention,
    ).to(device)

    print(f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    criterion = create_loss_fn(pad_idx)
    optimizer = Adam(model.parameters(), lr=args.lr)
    num_epochs = 2 if args.quick else args.epochs

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_path = CHECKPOINT_DIR / f"best_{args.model_type}.pt"
    best_val = float("inf")

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            TEACHER_FORCING_RATIO,
            CLIP_GRAD_NORM,
        )
        val_loss = evaluate_loss(model, val_loader, criterion, device)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(
            f"Epoch {epoch}/{num_epochs} | "
            f"train: {train_loss:.4f} | val: {val_loss:.4f}"
        )

        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(
                best_path, model, src_vocab, tgt_vocab, epoch, val_loss, args.model_type
            )

    plot_loss_curves(
        train_losses,
        val_losses,
        PLOT_DIR / f"loss_{args.model_type}.png",
        title=f"Loss ({args.model_type})",
    )

    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded checkpoint (epoch {ckpt['epoch']})")

    print(f"Test loss: {evaluate_loss(model, test_loader, criterion, device):.4f}")
    print(f"Test BLEU: {evaluate_bleu(model, test_ds, tgt_vocab, device):.2f}")

    examples = print_translation_examples(
        model, test_ds, src_vocab, tgt_vocab, device, num_examples=10
    )

    if use_attention:
        attn_examples = collect_attention_examples(examples, num_plots=3)
        if attn_examples:
            plot_multiple_attention_examples(
                attn_examples, ATTENTION_PLOT_DIR, prefix=args.model_type
            )


if __name__ == "__main__":
    main()
