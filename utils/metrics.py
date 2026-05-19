from typing import Sequence

import sacrebleu


def compute_bleu(hypotheses: Sequence[str], references: Sequence[str]) -> float:
    return sacrebleu.corpus_bleu(hypotheses, [list(references)]).score


def tokens_to_sentence(tokens: Sequence[str]) -> str:
    return " ".join(tokens)
