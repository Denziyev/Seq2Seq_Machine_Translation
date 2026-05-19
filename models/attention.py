import torch
import torch.nn as nn
import torch.nn.functional as F


class BahdanauAttention(nn.Module):
    # e_{t,i} = v^T tanh(W h_i + U s_t); alpha = softmax(e); c_t = sum_i alpha_{t,i} h_i

    def __init__(self, enc_hid_dim: int, dec_hid_dim: int, attn_dim: int) -> None:
        super().__init__()
        self.W_a = nn.Linear(enc_hid_dim, attn_dim, bias=False)
        self.U_a = nn.Linear(dec_hid_dim, attn_dim, bias=False)
        self.v_a = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self,
        hidden: torch.Tensor,
        encoder_outputs: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        energy = torch.tanh(
            self.W_a(encoder_outputs) + self.U_a(hidden).unsqueeze(1)
        )
        scores = self.v_a(energy).squeeze(2)
        scores = scores.masked_fill(~mask, float("-inf"))
        alpha = F.softmax(scores, dim=1)
        alpha = torch.nan_to_num(alpha, nan=0.0)
        context = torch.bmm(alpha.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, alpha
