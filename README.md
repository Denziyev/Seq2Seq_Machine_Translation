# Seq2Seq Machine Translation (GRU + Bahdanau Attention)

PyTorch implementation of German→English machine translation on **Multi30k** with:

- **Vanilla Seq2Seq** — decoder initialized from the encoder’s final hidden state only
- **Seq2Seq + Bahdanau attention** — additive attention implemented from scratch in `models/attention.py`

## Setup

```bash
cd project
pip install -r requirements.txt
```

## Training

Train the attention model (default in `config.py`):

```bash
python training/train.py
```

Train the vanilla (no attention) model:

```bash
python training/train.py --model-type vanilla
```

Quick smoke test (2 epochs):

```bash
python training/train.py --quick
python training/train.py --model-type vanilla --quick
```

Outputs:

- `checkpoints/best_{vanilla|attention}.pt` — best validation checkpoint
- `plots/loss_{vanilla|attention}.png` — train/val loss curves
- `plots/attention/attn_*.png` — attention heatmaps (attention model only)
- Test **BLEU** and 10 qualitative examples printed at the end

## Inference

```bash
python inference.py --sentence "ein mann in einem blauen hemd"
python inference.py --sentence "zwei hunde rennen im park" --show-attention --save-attention-plot plots/attention/inference_example.png
```

Use `--checkpoint path/to/best_vanilla.pt` for the vanilla model.

## Configuration

Edit `config.py` for `EMBEDDING_DIM`, `HIDDEN_DIM`, `BATCH_SIZE`, `LEARNING_RATE`, `NUM_EPOCHS`, `MAX_SENTENCE_LENGTH`, and `MODEL_TYPE`.

## Project layout

```
project/
├── data/          # Multi30k, tokenizer, vocab, dataset
├── models/        # encoder, decoder, attention, seq2seq
├── training/      # train.py, evaluate.py, loss.py
├── utils/         # collate, BLEU, plots
├── inference.py
├── config.py
└── requirements.txt
```
