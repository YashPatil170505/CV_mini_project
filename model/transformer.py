"""
model/transformer.py

Transformer Encoder + CTC Decoder for Number Plate OCR.

WHY CTC (Connectionist Temporal Classification)?
  - CTC does NOT require manually labeling which pixel corresponds to which character.
  - It lets the model figure out the alignment between the image and text on its own.
  - Much better suited for OCR than cross-entropy, where exact positioning matters.
  - Industry standard for text recognition (used in Google's OCR engine).

Architecture:
  CNN features (B, 28, 512) — 28 visual time-steps
    ↓
  Positional Encoding
    ↓
  Transformer Encoder (3 layers, 8 heads) — Multi-Head Self Attention
    ↓
  Linear → (B, 28, VOCAB_SIZE) — one prediction per time-step
    ↓
  CTC Loss / CTC Decode → Final plate string
"""

import torch
import torch.nn as nn
import math


# ─────────────────────────────────────────────────────────────────────────────
# VOCABULARY
# ─────────────────────────────────────────────────────────────────────────────

# CTC requires a special blank token (index 0)
BLANK_IDX = 0
VOCAB = ['<BLANK>'] + [str(i) for i in range(10)] + list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')

CHAR_TO_IDX = {ch: i for i, ch in enumerate(VOCAB)}
IDX_TO_CHAR = {i: ch for i, ch in enumerate(VOCAB)}
VOCAB_SIZE   = len(VOCAB)   # 37 tokens (1 blank + 10 digits + 26 letters)

# Legacy tokens (kept for compatibility with train.py)
PAD_IDX = BLANK_IDX
SOS_IDX = BLANK_IDX
EOS_IDX = BLANK_IDX


# ─────────────────────────────────────────────────────────────────────────────
# POSITIONAL ENCODING
# ─────────────────────────────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding adds position information to each token.
    Without this, the Transformer has no sense of left-to-right order.
    """
    def __init__(self, d_model, max_len=100, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position  = torch.arange(0, max_len).unsqueeze(1).float()
        div_term  = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ─────────────────────────────────────────────────────────────────────────────
# CTC TRANSFORMER MODEL
# ─────────────────────────────────────────────────────────────────────────────

class PlateTransformer(nn.Module):
    """
    Transformer Encoder + CTC head for license plate OCR.

    Unlike an encoder-decoder (which needs teacher forcing), this model:
      1. Encodes all 28 visual time-steps using self-attention
      2. Projects each time-step to a character probability distribution
      3. Uses CTC loss to handle alignment automatically

    This approach:
      - Trains faster (no auto-regressive decoding needed during training)
      - Is more accurate because CTC handles variable-length outputs naturally
      - Does not need SOS/EOS tokens
    """

    def __init__(
        self,
        d_model=512,
        nhead=8,
        num_encoder_layers=4,
        max_seq_len=28,
        dropout=0.1
    ):
        super().__init__()
        self.d_model = d_model

        # Positional encoding for the visual feature sequence
        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout)

        # Transformer Encoder (Multi-Head Self-Attention × num_encoder_layers)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,        # Pre-LN for more stable training
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
            enable_nested_tensor=False,
        )

        # CTC output head: for each of the 28 time-steps,
        # predict which character (or blank) it corresponds to
        self.ctc_head = nn.Linear(d_model, VOCAB_SIZE)

    def forward(self, src):
        """
        Forward pass for TRAINING with CTC loss.

        Args:
            src: (B, 28, d_model) — CNN feature sequence

        Returns:
            log_probs: (28, B, VOCAB_SIZE) — log probabilities
                       Shape required by torch.nn.CTCLoss
        """
        x = self.pos_encoding(src)                    # (B, 28, d_model)
        x = self.transformer_encoder(x)               # (B, 28, d_model)
        logits = self.ctc_head(x)                     # (B, 28, VOCAB_SIZE)

        # CTC Loss expects (T, B, C) format
        log_probs = logits.permute(1, 0, 2)           # (28, B, VOCAB_SIZE)
        log_probs = torch.nn.functional.log_softmax(log_probs, dim=2)
        return log_probs

    @torch.no_grad()
    def greedy_decode(self, src):
        """
        CTC Greedy Decoding for INFERENCE.

        Steps:
          1. Get the most likely character at each of the 28 time-steps
          2. Collapse repeated characters (e.g., RRJJ14 → RJ14)
          3. Remove blank tokens
          4. Return final plate string

        Args:
            src: (B, 28, d_model) — CNN features

        Returns:
            List of plate strings, one per batch item.
        """
        self.eval()
        x = self.pos_encoding(src)
        x = self.transformer_encoder(x)
        logits = self.ctc_head(x)                     # (B, 28, VOCAB_SIZE)

        # Greedy: pick the highest scoring class at each time step
        pred_tokens = logits.argmax(dim=2)            # (B, 28)

        results = []
        for b in range(pred_tokens.size(0)):
            tokens = pred_tokens[b].tolist()

            # CTC decode: collapse repeats, remove blanks
            decoded = []
            prev = None
            for t in tokens:
                if t != prev:
                    if t != BLANK_IDX:
                        decoded.append(IDX_TO_CHAR.get(t, ''))
                    prev = t

            results.append(''.join(decoded))

        return results


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = PlateTransformer(d_model=512)
    src   = torch.randn(2, 28, 512)
    log_probs = model(src)
    print(f"Log probs shape (training): {log_probs.shape}")  # (28, 2, 37)

    preds = model.greedy_decode(src)
    print(f"Decoded predictions: {preds}")
    print(f"Vocab size: {VOCAB_SIZE}")
