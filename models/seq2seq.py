from typing import List, Tuple

import torch
import torch.nn as nn

from models.decoder import DecoderRNN
from models.encoder import EncoderRNN


class Seq2Seq(nn.Module):
    def __init__(
        self,
        encoder: EncoderRNN,
        decoder: DecoderRNN,
        device: torch.device,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        self.pad_idx = pad_idx
        self.use_attention = decoder.use_attention

    def _make_src_mask(self, src: torch.Tensor) -> torch.Tensor:
        return src.ne(self.pad_idx)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        teacher_forcing_ratio: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        encoder_outputs, hidden = self.encoder(src)
        hidden = self.decoder._init_hidden(hidden)

        src_mask = self._make_src_mask(src) if self.use_attention else None
        enc_out = encoder_outputs if self.use_attention else None

        return self.decoder(
            tgt,
            hidden,
            encoder_outputs=enc_out,
            src_mask=src_mask,
            teacher_forcing_ratio=teacher_forcing_ratio,
        )

    def encode(self, src: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        encoder_outputs, hidden = self.encoder(src)
        hidden = self.decoder._init_hidden(hidden)
        return encoder_outputs, hidden, self._make_src_mask(src)

    @torch.no_grad()
    def greedy_decode(
        self,
        src: torch.Tensor,
        sos_idx: int,
        eos_idx: int,
        max_length: int = 50,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self.eval()
        batch_size = src.size(0)
        encoder_outputs, hidden, src_mask = self.encode(src)
        enc_out = encoder_outputs if self.use_attention else None

        input_token = torch.full((batch_size,), sos_idx, dtype=torch.long, device=self.device)
        predictions: List[torch.Tensor] = [input_token]
        attentions: List[torch.Tensor] = []

        for _ in range(max_length):
            logits, hidden, _, alpha = self.decoder.forward_step(
                input_token,
                hidden,
                encoder_outputs=enc_out,
                src_mask=src_mask if self.use_attention else None,
            )
            if alpha is not None:
                attentions.append(alpha)
            top1 = logits.argmax(dim=1)
            predictions.append(top1)
            input_token = top1
            if (top1 == eos_idx).all():
                break

        pred_tensor = torch.stack(predictions, dim=1)
        if attentions:
            attn_tensor = torch.stack(attentions, dim=1)
        else:
            attn_tensor = torch.zeros(batch_size, 0, device=self.device)
        return pred_tensor, attn_tensor

    @staticmethod
    def build(
        src_vocab_size: int,
        tgt_vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        enc_num_layers: int,
        dec_num_layers: int,
        rnn_type: str,
        dropout: float,
        pad_idx: int,
        device: torch.device,
        use_attention: bool = False,
    ) -> "Seq2Seq":
        encoder = EncoderRNN(
            vocab_size=src_vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=enc_num_layers,
            rnn_type=rnn_type,
            dropout=dropout,
            pad_idx=pad_idx,
        )
        decoder = DecoderRNN(
            vocab_size=tgt_vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            enc_hidden_dim=hidden_dim,
            num_layers=dec_num_layers,
            rnn_type=rnn_type,
            dropout=dropout,
            pad_idx=pad_idx,
            use_attention=use_attention,
            attn_dim=hidden_dim,
        )
        return Seq2Seq(encoder, decoder, device, pad_idx=pad_idx)
