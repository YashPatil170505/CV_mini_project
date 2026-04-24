"""
model/train.py

Upgraded Training Script — ResNet18 + CTC Transformer.

Key improvements over V1:
  ✅ ResNet18 pretrained backbone (ImageNet weights)
  ✅ CTC Loss (no character-level alignment needed)
  ✅ Albumentations augmentation (blur, brightness, rotation, noise)
  ✅ Learning rate scheduler (ReduceLROnPlateau)
  ✅ Gradient clipping for stable training
  ✅ GPU auto-detection (CUDA / MPS / CPU)

Usage:
  python -m model.train --epochs 50 --batch_size 16 --lr 0.0003
"""

import os
import csv
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALBUMENTATIONS = True
except ImportError:
    HAS_ALBUMENTATIONS = False
    from torchvision import transforms

from model.cnn_backbone import CNNBackbone
from model.transformer import PlateTransformer, CHAR_TO_IDX, BLANK_IDX, VOCAB_SIZE


# ─────────────────────────────────────────────────────────────────────────────
# AUGMENTATION PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def get_train_transforms():
    """
    Albumentations augmentation to simulate real parking lot conditions:
      - Blur       → simulate camera out-of-focus / moving car
      - Brightness → simulate low light / night conditions
      - Noise      → simulate low-quality cameras
      - Rotation   → handle tilted plates
    """
    if HAS_ALBUMENTATIONS:
        return A.Compose([
            A.Resize(64, 224),
            A.OneOf([
                A.MotionBlur(blur_limit=3),
                A.GaussianBlur(blur_limit=3),
            ], p=0.4),
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
            A.GaussNoise(var_limit=(10, 50), p=0.3),
            A.Rotate(limit=5, p=0.3),
            A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
            ToTensorV2(),
        ])
    else:
        # Fallback if albumentations not installed
        from torchvision import transforms
        return transforms.Compose([
            transforms.Resize((64, 224)),
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ])

def get_val_transforms():
    """Validation: only resize + normalize, no augmentation."""
    if HAS_ALBUMENTATIONS:
        return A.Compose([
            A.Resize(64, 224),
            A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
            ToTensorV2(),
        ])
    else:
        from torchvision import transforms
        return transforms.Compose([
            transforms.Resize((64, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ])


# ─────────────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────────────

class PlateDataset(Dataset):
    """
    Loads plate images and converts text labels to CTC token sequences.

    For CTC, we do NOT add SOS/EOS tokens.
    The label is simply a list of character indices.
    e.g., "MH12AB" → [22, 17, 1, 2, 10, 11]
    """

    def __init__(self, image_dir, labels_csv, transform=None, max_label_len=12):
        self.image_dir    = image_dir
        self.max_label_len = max_label_len
        self.transform    = transform
        self.use_albumentation = HAS_ALBUMENTATIONS and transform is not None

        # Read and validate samples
        self.samples = []
        with open(labels_csv, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_path = os.path.join(image_dir, row['filename'])
                text = row['plate_text'].strip().upper().replace(" ", "")
                # Only include samples with valid characters
                if os.path.exists(img_path) and len(text) >= 4:
                    # Check all characters are in vocab
                    if all(c in CHAR_TO_IDX for c in text):
                        self.samples.append((img_path, text))

        print(f"[Dataset] Loaded {len(self.samples)} valid samples.")

    def text_to_ctc_label(self, text):
        """
        Convert plate text to list of token indices (no SOS/EOS for CTC).
        Returns: list of ints, length = len(text)
        """
        return [CHAR_TO_IDX[c] for c in text if c in CHAR_TO_IDX]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, text = self.samples[idx]

        image = np.array(Image.open(img_path).convert('RGB'))

        if self.transform:
            if self.use_albumentation:
                transformed = self.transform(image=image)
                image = transformed['image'].float()
            else:
                image = Image.fromarray(image)
                image = self.transform(image)

        label = self.text_to_ctc_label(text)
        label_tensor  = torch.tensor(label, dtype=torch.long)
        label_length  = torch.tensor(len(label), dtype=torch.long)

        return image, label_tensor, label_length


def ctc_collate_fn(batch):
    """
    Custom collate for CTC — pads labels to same length within the batch.
    """
    images, labels, label_lengths = zip(*batch)
    images = torch.stack(images, 0)

    max_len  = max(l.size(0) for l in labels)
    padded   = torch.zeros(len(labels), max_len, dtype=torch.long)
    for i, lbl in enumerate(labels):
        padded[i, :lbl.size(0)] = lbl

    label_lengths = torch.stack(label_lengths, 0)
    return images, padded, label_lengths


def get_dataloaders(image_dir, labels_csv, batch_size=16):
    """70% train / 15% val / 15% test split."""
    full_train = PlateDataset(image_dir, labels_csv, transform=get_train_transforms())
    full_val   = PlateDataset(image_dir, labels_csv, transform=get_val_transforms())

    total   = len(full_train)
    train_n = int(0.70 * total)
    val_n   = int(0.15 * total)
    test_n  = total - train_n - val_n

    indices = list(range(total))
    import random; random.seed(42)
    random.shuffle(indices)

    train_idx = indices[:train_n]
    val_idx   = indices[train_n:train_n + val_n]

    from torch.utils.data import Subset
    train_set = Subset(full_train, train_idx)
    val_set   = Subset(full_val,   val_idx)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              collate_fn=ctc_collate_fn, num_workers=0)
    val_loader   = DataLoader(val_set,   batch_size=batch_size, shuffle=False,
                              collate_fn=ctc_collate_fn, num_workers=0)

    print(f"[Split] Train: {len(train_set)} | Val: {len(val_set)} | Test: {test_n}")
    return train_loader, val_loader


# ─────────────────────────────────────────────────────────────────────────────
# ACCURACY METRICS
# ─────────────────────────────────────────────────────────────────────────────

def ctc_greedy_decode_batch(log_probs):
    """
    Decode a batch of CTC log-probability outputs.
    log_probs: (T, B, V)
    Returns: list of decoded strings
    """
    pred_tokens = log_probs.argmax(dim=2).permute(1, 0)  # (B, T)
    results = []
    for b in range(pred_tokens.size(0)):
        tokens = pred_tokens[b].tolist()
        decoded = []
        prev = None
        for t in tokens:
            if t != prev:
                if t != BLANK_IDX:
                    from model.transformer import IDX_TO_CHAR
                    decoded.append(IDX_TO_CHAR.get(t, ''))
                prev = t
        results.append(''.join(decoded))
    return results


def compute_metrics(log_probs, labels, label_lengths):
    """
    Compute Character Accuracy and Full Plate Accuracy from CTC output.
    """
    preds = ctc_greedy_decode_batch(log_probs)

    char_correct  = 0
    char_total    = 0
    plate_correct = 0
    from model.transformer import IDX_TO_CHAR

    for i, pred in enumerate(preds):
        length  = label_lengths[i].item()
        gt_idxs = labels[i, :length].tolist()
        gt_text = ''.join(IDX_TO_CHAR.get(c, '') for c in gt_idxs)

        # Character accuracy
        for p_char, g_char in zip(pred, gt_text):
            char_total   += 1
            if p_char == g_char:
                char_correct += 1
        char_total += abs(len(pred) - len(gt_text))

        # Full plate accuracy
        if pred == gt_text:
            plate_correct += 1

    char_acc  = char_correct / max(char_total, 1)
    plate_acc = plate_correct / len(preds)
    return char_acc, plate_acc


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def train(args):
    # Auto-select best available device
    if torch.cuda.is_available():
        device = 'cuda'
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    print(f"[Device] Training on: {device.upper()}")

    # ── Models ────────────────────────────────────────────────────────────
    cnn         = CNNBackbone(feature_dim=512, pretrained=True).to(device)
    transformer = PlateTransformer(d_model=512, nhead=8, num_encoder_layers=4).to(device)

    # ── CTC Loss ──────────────────────────────────────────────────────────
    ctc_loss = nn.CTCLoss(blank=BLANK_IDX, reduction='mean', zero_infinity=True)

    # ── Optimizer ─────────────────────────────────────────────────────────
    # Lower LR for pretrained ResNet (fine-tuning), higher for Transformer
    params = [
        {'params': cnn.feature_extractor.parameters(), 'lr': args.lr * 0.1},
        {'params': cnn.projection.parameters(),         'lr': args.lr},
        {'params': transformer.parameters(),             'lr': args.lr},
    ]
    optimizer = torch.optim.AdamW(params, weight_decay=1e-4)

    # Reduce LR when validation loss plateaus
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )

    # ── Data ──────────────────────────────────────────────────────────────
    train_loader, val_loader = get_dataloaders(
        args.image_dir, args.labels_csv, args.batch_size
    )

    # Input length for CTC (same for all since CNN always outputs 28 steps)
    input_length = 28

    best_val_loss = float('inf')
    os.makedirs('checkpoints', exist_ok=True)

    print("\n" + "="*65)
    print(f"  Starting Training: {args.epochs} epochs | Batch: {args.batch_size} | LR: {args.lr}")
    print("="*65)

    for epoch in range(1, args.epochs + 1):

        # ── TRAIN ──────────────────────────────────────────────────────
        cnn.train(); transformer.train()
        train_loss = 0.0

        for images, labels, label_lengths in train_loader:
            images        = images.to(device)
            labels        = labels.to(device)
            label_lengths = label_lengths.to(device)

            # Forward
            features  = cnn(images)                    # (B, 28, 512)
            log_probs = transformer(features)          # (T=28, B, V)

            # CTC loss needs input lengths (all 28 for our model)
            B = images.size(0)
            input_lengths = torch.full((B,), input_length, dtype=torch.long).to(device)

            loss = ctc_loss(log_probs, labels, input_lengths, label_lengths)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(cnn.parameters()) + list(transformer.parameters()),
                max_norm=5.0
            )
            optimizer.step()
            train_loss += loss.item()

        avg_train = train_loss / len(train_loader)

        # ── VALIDATE ───────────────────────────────────────────────────
        cnn.eval(); transformer.eval()
        val_loss = 0.0
        char_accs, plate_accs = [], []

        with torch.no_grad():
            for images, labels, label_lengths in val_loader:
                images        = images.to(device)
                labels        = labels.to(device)
                label_lengths = label_lengths.to(device)

                features  = cnn(images)
                log_probs = transformer(features)

                B = images.size(0)
                input_lengths = torch.full((B,), input_length, dtype=torch.long).to(device)

                loss = ctc_loss(log_probs, labels, input_lengths, label_lengths)
                val_loss += loss.item()

                ca, pa = compute_metrics(
                    log_probs.cpu(), labels.cpu(), label_lengths.cpu()
                )
                char_accs.append(ca); plate_accs.append(pa)

        avg_val   = val_loss / len(val_loader)
        avg_char  = np.mean(char_accs)
        avg_plate = np.mean(plate_accs)

        scheduler.step(avg_val)

        print(
            f"Epoch [{epoch:03d}/{args.epochs}] "
            f"Train Loss: {avg_train:.4f} | "
            f"Val Loss: {avg_val:.4f} | "
            f"Char Acc: {avg_char*100:.1f}% | "
            f"Plate Acc: {avg_plate*100:.1f}%"
        )

        # Save best
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save({
                'cnn': cnn.state_dict(),
                'transformer': transformer.state_dict(),
                'epoch': epoch,
                'val_loss': avg_val,
                'char_acc': avg_char,
            }, 'checkpoints/best_model.pth')
            print(f"  ✅ Best model saved! (val_loss={avg_val:.4f}, char_acc={avg_char*100:.1f}%)")

    print("\n✅ Training complete! Best model saved to checkpoints/best_model.pth")


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ANPR — ResNet18 + CTC Transformer")
    parser.add_argument('--image_dir',  default='data/images',     help='Plate images folder')
    parser.add_argument('--labels_csv', default='data/labels.csv', help='Labels CSV file')
    parser.add_argument('--epochs',     type=int,   default=50)
    parser.add_argument('--batch_size', type=int,   default=16)
    parser.add_argument('--lr',         type=float, default=3e-4)
    args = parser.parse_args()
    train(args)
