#!/usr/bin/env python
"""
Train ECAPA-TDNN embeddings + MLP classifier for seiyuu identification.
- 掃描 data/speaker_train_raw/<speaker>/*.wav
- 切 segments -> ECAPA embedding -> MLP
- 儲存 data/ecapa_classifier.pt 與 data/ecapa_label_mapping.json
"""

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import numpy as np
import torch
from speechbrain.inference import EncoderClassifier
from torch import nn
from torch.utils.data import DataLoader, Dataset

# ----------------------------
# Config
# ----------------------------
DATA_ROOT = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_ROOT / "speaker_train_raw"
MODEL_PATH = DATA_ROOT / "ecapa_classifier.pt"
LABEL_MAP_PATH = DATA_ROOT / "ecapa_label_mapping.json"

SEG_LEN = 3.0  # seconds
HOP_LEN = 1.5  # seconds
MIN_SEG_SEC = 1.0
SAMPLE_RATE = 16000
BATCH_SIZE = 64
EPOCHS = 50
LR = 1e-3
HIDDEN_SIZE = 256
EARLY_STOP_PATIENCE = 5
VAL_SPLIT = 0.2
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------
# Utilities
# ----------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def simple_vad_trim(wav: np.ndarray, top_db: float = 25.0) -> np.ndarray:
    """簡單移除靜音。"""
    trimmed, _ = librosa.effects.trim(wav, top_db=top_db)
    return trimmed


def slice_segments(wav: np.ndarray, sr: int) -> List[np.ndarray]:
    """以滑動窗切段。"""
    seg_samples = int(SEG_LEN * sr)
    hop_samples = int(HOP_LEN * sr)
    min_samples = int(MIN_SEG_SEC * sr)
    segments = []
    for start in range(0, max(len(wav) - seg_samples + 1, 1), hop_samples):
        end = start + seg_samples
        seg = wav[start:end]
        if len(seg) < min_samples:
            continue
        if len(seg) < seg_samples:
            seg = np.pad(seg, (0, seg_samples - len(seg)))
        segments.append(seg)
    return segments


def load_segments() -> Tuple[List[np.ndarray], List[str]]:
    """載入所有 speaker 的 segments 與標籤。"""
    all_segments = []
    all_labels = []
    for speaker_dir in sorted(RAW_DIR.glob("*")):
        if not speaker_dir.is_dir():
            continue
        label = speaker_dir.name
        wav_files = sorted(speaker_dir.glob("*.wav"))
        if not wav_files:
            continue
        for wav_path in wav_files:
            wav, sr = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
            wav = simple_vad_trim(wav)
            segs = slice_segments(wav, sr)
            all_segments.extend(segs)
            all_labels.extend([label] * len(segs))
    return all_segments, all_labels


class SegmentDataset(Dataset):
    def __init__(self, embeddings: torch.Tensor, labels: torch.Tensor):
        self.embeddings = embeddings
        self.labels = labels

    def __len__(self):
        return self.embeddings.size(0)

    def __getitem__(self, idx):
        return self.embeddings[idx], self.labels[idx]


class MLPClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def make_dataloaders(
    embeddings: torch.Tensor, labels: torch.Tensor, num_classes: int
) -> Tuple[DataLoader, DataLoader]:
    """對每個 speaker 80/20 切分後組成 train/val。"""
    indices_per_spk: Dict[int, List[int]] = {i: [] for i in range(num_classes)}
    for idx, lab in enumerate(labels.tolist()):
        indices_per_spk[lab].append(idx)

    train_idx, val_idx = [], []
    for _, idxs in indices_per_spk.items():
        random.shuffle(idxs)
        split = int(len(idxs) * (1 - VAL_SPLIT))
        train_idx.extend(idxs[:split])
        val_idx.extend(idxs[split:])

    train_ds = SegmentDataset(embeddings[train_idx], labels[train_idx])
    val_ds = SegmentDataset(embeddings[val_idx], labels[val_idx])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, val_loader


def compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


def train():
    set_seed(SEED)

    if not RAW_DIR.exists():
        print(f"[train] {RAW_DIR} 不存在，請先放資料。")
        return

    segments, labels_str = load_segments()
    if not segments:
        print("[train] 找不到任何訓練樣本，請放 wav 到 data/speaker_train_raw/<speaker>/")
        return

    label_to_idx = {name: i for i, name in enumerate(sorted(set(labels_str)))}
    idx_to_label = {str(i): name for name, i in label_to_idx.items()}
    labels = torch.tensor([label_to_idx[l] for l in labels_str], dtype=torch.long)

    print(f"[train] Speakers: {label_to_idx}")
    counts = {spk: labels_str.count(spk) for spk in label_to_idx}
    print(f"[train] Samples per speaker: {counts}")

    device = torch.device(DEVICE)
    encoder = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        run_opts={"device": DEVICE},
    )
    encoder.eval()

    # 取得 embedding
    all_embeddings: List[torch.Tensor] = []
    with torch.no_grad():
        for seg in segments:
            wav_tensor = torch.tensor(seg, dtype=torch.float32, device=device).unsqueeze(0)
            emb = encoder.encode_batch(wav_tensor).squeeze(0).squeeze(0)
            all_embeddings.append(emb.cpu())
    embeddings = torch.stack(all_embeddings, dim=0)

    train_loader, val_loader = make_dataloaders(embeddings, labels, len(label_to_idx))
    input_dim = embeddings.shape[1]
    num_classes = len(label_to_idx)

    model = MLPClassifier(input_dim, HIDDEN_SIZE, num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    best_val_loss = math.inf
    patience = EARLY_STOP_PATIENCE
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        train_acc = 0.0
        total_train = 0
        for feats, labs in train_loader:
            feats = feats.to(device)
            labs = labs.to(device)
            optimizer.zero_grad()
            logits = model(feats)
            loss = criterion(logits, labs)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * feats.size(0)
            train_acc += compute_accuracy(logits.detach(), labs) * feats.size(0)
            total_train += feats.size(0)

        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        total_val = 0
        with torch.no_grad():
            for feats, labs in val_loader:
                feats = feats.to(device)
                labs = labs.to(device)
                logits = model(feats)
                loss = criterion(logits, labs)
                val_loss += loss.item() * feats.size(0)
                val_acc += compute_accuracy(logits, labs) * feats.size(0)
                total_val += feats.size(0)

        train_loss /= max(total_train, 1)
        val_loss /= max(total_val, 1)
        train_acc /= max(total_train, 1)
        val_acc /= max(total_val, 1)

        print(
            f"[epoch {epoch:03d}] train_loss={train_loss:.4f} "
            f"train_acc={train_acc:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience = EARLY_STOP_PATIENCE
            best_state = model.state_dict()
        else:
            patience -= 1
            if patience <= 0:
                print("[train] Early stopping.")
                break

    if best_state is None:
        best_state = model.state_dict()

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "input_dim": input_dim,
            "num_classes": num_classes,
            "hidden_dim": HIDDEN_SIZE,
        },
        MODEL_PATH,
    )
    with open(LABEL_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(idx_to_label, f, ensure_ascii=False, indent=2)

    print(f"[train] Saved model to {MODEL_PATH}")
    print(f"[train] Saved label mapping to {LABEL_MAP_PATH}")
    print(f"[train] Speakers and counts: {counts}")


if __name__ == "__main__":
    train()
