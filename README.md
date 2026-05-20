# Neural Machine Translation with Seq2Seq and Bahdanau Attention

PyTorch implementation of German–English machine translation using recurrent encoder–decoder models on the Multi30k dataset. The project compares a **vanilla Seq2Seq** baseline (context from the final encoder state only) against a **Bahdanau attention** model with additive alignment.

## Overview

Sequence-to-sequence (Seq2Seq) models map a variable-length source sequence to a target sequence through two RNNs. The **encoder** reads the German sentence and produces a sequence of hidden states; the **decoder** generates English tokens one step at a time. In the vanilla model, only the encoder’s **final hidden state** initializes the decoder, which limits access to early source tokens on long sentences.

**Bahdanau attention** addresses this by letting the decoder attend over all encoder hidden states at each step. A **context vector** is computed as a weighted sum of encoder outputs, where weights \(\alpha_{t,i}\) reflect alignment between decoder state \(s_t\) and source position \(i\). This project uses single-layer **GRU** cells, **teacher forcing** during training, and **greedy decoding** at inference.

## Features

- Vanilla Seq2Seq and Bahdanau attention (from scratch, no `nn.MultiheadAttention`)
- Multi30k de→en with length filtering and vocabulary control
- Teacher forcing, gradient clipping, Adam optimizer
- Corpus BLEU via [sacrebleu](https://github.com/mjpost/sacrebleu)
- Training/validation loss curves and attention heatmaps
- Checkpointing and standalone inference script

## Architecture

| Component | Description |
|-----------|-------------|
| **Encoder** | Token embedding → dropout → unidirectional GRU; outputs all step hidden states and final state |
| **Decoder** | Token embedding; at each step, predicts next token from RNN output |
| **Vanilla context** | Decoder initialized from encoder final hidden state only |
| **Attention context** | \(c_t = \sum_i \alpha_{t,i} h_i\); decoder input is \(\mathrm{concat}(\mathrm{embed}_t, c_t)\) |
| **Output** | Linear projection over vocabulary; cross-entropy with padding ignored |
| **Teacher forcing** | With probability 0.5, feed ground-truth previous token instead of model prediction |

## Bahdanau Attention

Additive (Bahdanau) scoring for decoder step \(t\) and source position \(i\):

\[
e_{t,i} = v_a^\top \tanh(W_a h_i + U_a s_t)
\]

\[
\alpha_{t,i} = \frac{\exp(e_{t,i})}{\sum_j \exp(e_{t,j})}
\]

\[
c_t = \sum_i \alpha_{t,i} h_i
\]

Padding positions are masked before the softmax. Implementation: `models/attention.py`.

## Dataset

- **Corpus:** [Multi30k](https://github.com/multi30k/dataset) German–English (task 1)
- **Splits:** training data (90% train / 10% val from train split + official val), test on Flickr 2016
- **Filter:** sentences with at most **15 tokens** (after tokenization)
- **Preprocessing:** lowercasing, regex tokenization, `min_freq=2`, max vocab 10k
- **Special tokens:** `<pad>`, `<sos>`, `<eos>`, `<unk>`

Raw data is downloaded automatically to `data/raw/` on first run.

## Project Structure

```
.
├── config.py
├── inference.py
├── requirements.txt
├── data/
│   ├── dataset.py
│   ├── tokenizer.py
│   └── vocab.py
├── models/
│   ├── encoder.py
│   ├── decoder.py
│   ├── attention.py
│   └── seq2seq.py
├── training/
│   ├── train.py
│   ├── evaluate.py
│   └── loss.py
├── utils/
│   ├── data_utils.py
│   ├── metrics.py
│   └── visualization.py
├── plots/
│   ├── loss_vanilla.png
│   ├── loss_attention.png
│   └── attention/
│       ├── attention_1.png
│       ├── attention_2.png
│       └── attention_3.png
└── checkpoints/          # not tracked (train locally)
```

## Installation

```bash
git clone <repository-url>
cd <repo>
pip install -r requirements.txt
```

Requirements: Python 3.10+, PyTorch, matplotlib, sacrebleu, tqdm.

## Training

```bash
# Bahdanau attention (default)
python training/train.py --model-type attention

# Vanilla Seq2Seq
python training/train.py --model-type vanilla

# Both models sequentially
python training/train.py --train-both
```

Hyperparameters are set in `config.py` (embedding 256, hidden 512, batch 64, 10 epochs, LR 1e-3).

Checkpoints are saved to `checkpoints/best_{vanilla,attention}.pt` (best validation loss).

## Usage

```bash
python inference.py --sentence "ein mann in einem blauen hemd"
python inference.py --checkpoint checkpoints/best_vanilla.pt --sentence "eine frau isst ein brot"
python inference.py --show-attention --save-attention-plot plots/attention/inference.png \
  --sentence "eine gruppe von menschen steht vor einem iglu"
```

## Results

Test-set evaluation after full training (greedy decoding, sacrebleu corpus BLEU):

| Model | Test BLEU | Best val. loss | Epoch (checkpoint) |
|-------|-----------|----------------|--------------------|
| Vanilla Seq2Seq | **16.86** | 3.71 | 5 |
| + Bahdanau attention | **24.38** | 3.44 | 3 |

Attention improves BLEU by **+7.5** points. The attention model reaches lower validation loss and better test BLEU because the decoder can retrieve relevant source positions at each step instead of compressing the full sentence into a single fixed-size vector. Gains are most visible on longer inputs and rare words where the vanilla bottleneck loses information.

## Learning Curves

| Vanilla | Attention |
|---------|-----------|
| ![Vanilla loss](plots/loss_vanilla.png) | ![Attention loss](plots/loss_attention.png) |

Training and validation loss decrease for both models; the attention variant typically achieves lower validation loss with comparable or faster convergence.

## Attention Visualizations

Each heatmap shows alignment weights \(\alpha_{t,i}\): **columns** are source (German) tokens, **rows** are generated target tokens. Brighter cells indicate stronger attention.

| Example 1 | Example 2 | Example 3 |
|-----------|-----------|-----------|
| ![Attention 1](plots/attention/attention_1.png) | ![Attention 2](plots/attention/attention_2.png) | ![Attention 3](plots/attention/attention_3.png) |

Diagonal or localized bright regions suggest the model aligns output words with plausible source positions (e.g. nouns with nouns, verbs with verbs).

## Example Translations

| Source (de) | Reference (en) | Vanilla | Attention |
|-------------|----------------|---------|-----------|
| eine gruppe von menschen steht vor einem iglu | a group of people standing in front of an igloo | a group of people standing in front of a \<unk\> \<unk\> . | a group of people are standing in front of a brick . |
| ein kleiner junge spielt mit einem ball | a little boy playing with a ball | a little boy playing with a ball ball with a ball ball . | a small boy plays playing ball ball ball ball ball ball ball . |
| eine frau isst ein brot | a woman is eating a piece of bread | a woman is eating a \<unk\> a a a . . | a woman eats a bread an bread an object . |
| ein mann in einem blauen hemd | a man in a blue shirt | a man in a blue shirt shirt is a blue shirt . | a man in a blue shirt shirt shirt shirt shirt shirt . |

Attention helps on some lexical choices (e.g. *brot* → *bread*) but both models remain imperfect under greedy decoding and limited training.

## Observed Errors

- **Repetition loops:** greedy decoding often repeats phrases (*ball ball ball*, *shirt shirt*).
- **Unknown tokens:** rare words (*iglu*, *weisse*) map to \<unk\> or wrong substitutes.
- **Greedy decoding:** no beam search; locally optimal tokens accumulate errors.
- **Overfitting:** validation loss can plateau while train loss keeps dropping on longer runs; small vocabulary and short sentences limit generalization.

## Future Improvements

- Beam search and length normalization
- BPE or SentencePiece subword tokenization
- Bidirectional encoder, deeper stacks, dropout tuning
- Transformer baselines and comparison on larger parallel corpora

## Technical Details

| Item | Choice |
|------|--------|
| Framework | PyTorch |
| RNN | Single-layer GRU (encoder & decoder) |
| Attention | Additive Bahdanau, manual implementation |
| Loss | CrossEntropyLoss (`ignore_index=pad`) |
| Optimizer | Adam, gradient clip norm 1.0 |
| Metric | sacrebleu corpus BLEU |
| Decoding | Greedy, max length 50 |

## Conclusion

This project implements a complete attention-based NMT pipeline from data loading through evaluation and visualization. The vanilla Seq2Seq baseline (BLEU 16.86) confirms the difficulty of encoding a full sentence in one vector; Bahdanau attention (BLEU 24.38) demonstrates that explicit alignment substantially improves translation quality on Multi30k under the same training setup. The codebase is modular and suitable for coursework extensions such as beam search, ablation studies, or encoder depth experiments.
