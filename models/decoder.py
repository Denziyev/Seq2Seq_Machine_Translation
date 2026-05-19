from typing import Optional, Tuple

import torch
import torch.nn as nn

from models.attention import BahdanauAttention


class DecoderRNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        enc_hidden_dim: int,
        num_layers: int = 1,
        rnn_type: str = "GRU",
        dropout: float = 0.1,
        pad_idx: int = 0,
        use_attention: bool = False,
        attn_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.enc_hidden_dim = enc_hidden_dim
        self.use_attention = use_attention
        self.rnn_type = rnn_type.upper()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)

        rnn_input_dim = embedding_dim + enc_hidden_dim if use_attention else embedding_dim
        rnn_cls = nn.GRU if self.rnn_type == "GRU" else nn.LSTM
        self.rnn = rnn_cls(
            rnn_input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        if use_attention:
            attn_dim = attn_dim or hidden_dim
            self.attention = BahdanauAttention(enc_hidden_dim, hidden_dim, attn_dim)
            self.fc_out = nn.Linear(hidden_dim + enc_hidden_dim + embedding_dim, vocab_size)
        else:
            self.attention = None
            self.fc_out = nn.Linear(hidden_dim, vocab_size)

        self.enc_hidden_proj = (
            nn.Linear(enc_hidden_dim, hidden_dim) if enc_hidden_dim != hidden_dim else None
        )

    def _init_hidden(self, encoder_hidden: torch.Tensor) -> torch.Tensor:
        if self.enc_hidden_proj is None:
            return encoder_hidden
        batch = encoder_hidden.size(1)
        flat = encoder_hidden.transpose(0, 1).contiguous().view(
            encoder_hidden.size(0), batch, -1
        )
        return self.enc_hidden_proj(flat).transpose(0, 1).contiguous()

    def forward_step(
        self,
        input_token: torch.Tensor,
        hidden: torch.Tensor,
        encoder_outputs: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        embedded = self.dropout(self.embedding(input_token))

        if self.use_attention:
            assert encoder_outputs is not None and src_mask is not None
            context, alpha = self.attention(hidden[-1], encoder_outputs, src_mask)
            rnn_input = torch.cat([embedded, context], dim=1).unsqueeze(1)
            output, hidden = self.rnn(rnn_input, hidden)
            output = output.squeeze(1)
            logits = self.fc_out(torch.cat([output, context, embedded], dim=1))
            return logits, hidden, output, alpha

        rnn_input = embedded.unsqueeze(1)
        output, hidden = self.rnn(rnn_input, hidden)
        output = output.squeeze(1)
        logits = self.fc_out(output)
        return logits, hidden, output, None

    def forward(
        self,
        tgt: torch.Tensor,
        hidden: torch.Tensor,
        encoder_outputs: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
        teacher_forcing_ratio: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, tgt_len = tgt.size()
        outputs = []
        attentions = []
        input_token = tgt[:, 0]

        for t in range(1, tgt_len):
            logits, hidden, _, alpha = self.forward_step(
                input_token, hidden, encoder_outputs, src_mask
            )
            outputs.append(logits)
            if alpha is not None:
                attentions.append(alpha)

            if torch.rand(1).item() < teacher_forcing_ratio:
                input_token = tgt[:, t]
            else:
                input_token = logits.argmax(dim=1)

        outputs = torch.stack(outputs, dim=1)
        if attentions:
            attentions = torch.stack(attentions, dim=1)
        else:
            attentions = torch.zeros(batch_size, 0, device=tgt.device)
        return outputs, attentions
