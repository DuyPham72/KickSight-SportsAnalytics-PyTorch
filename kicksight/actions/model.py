"""Spatiotemporal Action Interaction Head — dense per-frame variant.

Emits logits per frame per class (3 fg classes). Background is implicit:
a frame with all low probabilities is background.

Input per window:
  player_feat: (B, W, Np, Dp)   Dp=9
  player_mask: (B, W, Np) bool
  ball_feat:   (B, W, Db)       Db=6
  ball_mask:   (B, W) bool
Output: (B, W, Cfg)   Cfg=3   (per-frame class logits)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

FG_CLASSES = ["pass", "kick", "goal"]


def _sin_pos(W, d, device):
    """Sin-cos positional encoding, (W, d)."""
    pe = torch.zeros(W, d, device=device)
    pos = torch.arange(W, device=device).float().unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, device=device).float()
                    * -(torch.log(torch.tensor(10000.0)) / d))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class BallPlayerAttention(nn.Module):
    def __init__(self, d_model=128):
        super().__init__()
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.scale = d_model ** -0.5

    def forward(self, ball, players, mask):
        q = self.q(ball).unsqueeze(-2)
        k = self.k(players)
        v = self.v(players)
        attn = (q * k).sum(-1) * self.scale
        attn = attn.masked_fill(~mask, -1e4)
        attn = F.softmax(attn, dim=-1)
        out = (attn.unsqueeze(-1) * v).sum(dim=-2)
        return out, attn


class ActionHead(nn.Module):
    def __init__(self, player_dim=9, ball_dim=6, pitch_dim=4, d_model=128,
                 num_fg_classes=3, temporal_kernel=7, temporal_layers=3,
                 dropout=0.3, soft_ball_gate=False):
        super().__init__()
        # soft gate: frames without a ball get a learned embedding instead of zeros, so the
        # temporal stack can still use player motion and knows the ball is missing
        self.no_ball = nn.Parameter(torch.zeros(2 * d_model)) if soft_ball_gate else None
        self.player_proj = nn.Sequential(
            nn.Linear(player_dim, d_model), nn.GELU(),
            nn.Linear(d_model, d_model))
        # ball input: raw ball feats + pitch feats concatenated
        self.ball_proj = nn.Sequential(
            nn.Linear(ball_dim + pitch_dim, d_model), nn.GELU(),
            nn.Linear(d_model, d_model))
        self.attn = BallPlayerAttention(d_model)

        # dilated temporal conv stack for multi-scale context
        layers = []
        in_ch = 2 * d_model
        for i in range(temporal_layers):
            dil = 2 ** i
            layers.append(nn.Conv1d(
                in_ch, d_model, temporal_kernel,
                padding=(temporal_kernel // 2) * dil, dilation=dil))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            in_ch = d_model
        self.temporal = nn.Sequential(*layers)

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_fg_classes),
        )

    def forward(self, player_feat, player_mask, ball_feat, ball_mask,
                pitch_feat=None, pitch_mask=None):
        p = self.player_proj(player_feat)
        if pitch_feat is None:
            # zero-pad to match ball_proj input dim
            B, W, _ = ball_feat.shape
            pitch_feat = torch.zeros(B, W, self.ball_proj[0].in_features - ball_feat.shape[-1],
                                     device=ball_feat.device)
        ball_input = torch.cat([ball_feat, pitch_feat], dim=-1)
        b = self.ball_proj(ball_input)
        if self.no_ball is None:
            agg, _ = self.attn(b, p, player_mask & ball_mask.unsqueeze(-1))
            fused = torch.cat([b, agg], dim=-1) * ball_mask.unsqueeze(-1)
        else:
            agg, _ = self.attn(b, p, player_mask)
            agg = agg * player_mask.any(-1, keepdim=True)
            m = ball_mask.unsqueeze(-1)
            fused = torch.cat([b * m, agg], dim=-1) + (~m) * self.no_ball
        x = fused.transpose(1, 2)                 # (B, 2D, W)
        x = self.temporal(x)                      # (B, D, W)
        x = x.transpose(1, 2)                     # (B, W, D)
        return self.classifier(x)                 # (B, W, Cfg)


class ActionHeadDeep(nn.Module):
    """Deeper variant: 2-layer cross-attn + Transformer temporal encoder.

    Same inputs/outputs as ActionHead so training/eval code is unchanged.
    """

    def __init__(self, player_dim=9, ball_dim=6, pitch_dim=4, d_model=192,
                 num_fg_classes=3, nhead=6, enc_layers=4, dropout=0.2):
        super().__init__()
        self.d_model = d_model
        self.player_proj = nn.Sequential(
            nn.Linear(player_dim, d_model), nn.GELU(),
            nn.Linear(d_model, d_model))
        self.ball_proj = nn.Sequential(
            nn.Linear(ball_dim + pitch_dim, d_model), nn.GELU(),
            nn.Linear(d_model, d_model))
        self.attn1 = BallPlayerAttention(d_model)
        self.attn2 = BallPlayerAttention(d_model)
        self.fuse_norm = nn.LayerNorm(2 * d_model)
        self.to_enc = nn.Linear(2 * d_model, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model,
            dropout=dropout, activation="gelu", batch_first=True,
            norm_first=True)
        self.temporal = nn.TransformerEncoder(enc_layer, num_layers=enc_layers)
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model), nn.Dropout(dropout),
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_fg_classes),
        )

    def forward(self, player_feat, player_mask, ball_feat, ball_mask,
                pitch_feat=None, pitch_mask=None):
        p = self.player_proj(player_feat)
        if pitch_feat is None:
            B, W, _ = ball_feat.shape
            pitch_feat = torch.zeros(B, W, self.ball_proj[0].in_features - ball_feat.shape[-1],
                                     device=ball_feat.device)
        b = self.ball_proj(torch.cat([ball_feat, pitch_feat], dim=-1))
        mask = player_mask & ball_mask.unsqueeze(-1)
        agg1, _ = self.attn1(b, p, mask)
        b2 = b + agg1
        agg2, _ = self.attn2(b2, p, mask)
        fused = torch.cat([b2, agg2], dim=-1) * ball_mask.unsqueeze(-1)
        fused = self.fuse_norm(fused)
        x = self.to_enc(fused)                        # (B, W, D)
        x = x + _sin_pos(x.size(1), x.size(2), x.device).unsqueeze(0)
        # transformer attends across time; mask out ball-less frames
        key_pad = ~ball_mask                           # True = pad
        x = self.temporal(x, src_key_padding_mask=key_pad)
        return self.classifier(x)                      # (B, W, Cfg)
