from pathlib import Path
from typing import Dict, List, Optional, Tuple

import json
import librosa
import numpy as np
import torch
import torch.nn.functional as F
import whisper
from speechbrain.inference import EncoderClassifier

# 路徑設定
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
AUDIO_DIR = DATA_DIR / "audio"
MODEL_PATH = DATA_DIR / "ecapa_classifier.pt"
LABEL_MAP_PATH = DATA_DIR / "ecapa_label_mapping.json"

AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# Whisper ASR
whisper_model = whisper.load_model("small")

# ECAPA encoder
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
encoder = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    run_opts={"device": DEVICE},
)
encoder.eval()

# 分類器與標籤載入
classifier: Optional[torch.nn.Module] = None
label_mapping: Dict[int, str] = {}
has_classifier = False
if MODEL_PATH.exists() and LABEL_MAP_PATH.exists():
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
    input_dim = ckpt.get("input_dim")
    num_classes = ckpt.get("num_classes")
    hidden_dim = ckpt.get("hidden_dim", 256)
    classifier = torch.nn.Sequential(
        torch.nn.Linear(input_dim, hidden_dim),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden_dim, num_classes),
    ).to(DEVICE)
    state_dict = ckpt["state_dict"]
    # 若鍵有 "net." 前綴則移除
    if any(k.startswith("net.") for k in state_dict.keys()):
        state_dict = {k.replace("net.", ""): v for k, v in state_dict.items()}
    classifier.load_state_dict(state_dict, strict=False)
    classifier.eval()
    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        raw_map = json.load(f)
    label_mapping = {int(k): v for k, v in raw_map.items()}
    has_classifier = True
else:
    print("[pipeline] No trained classifier found; speaker will be 'unknown'.")


def preprocess_segment(waveform: np.ndarray, sr: int) -> np.ndarray:
    """簡單靜音去除，保持至少 0.5 秒。"""
    trimmed, _ = librosa.effects.trim(waveform, top_db=25)
    if len(trimmed) >= int(0.5 * sr):
        return trimmed
    return waveform


def segment_to_embedding(waveform: np.ndarray, sr: int) -> np.ndarray:
    """取得 ECAPA embedding。"""
    if sr != 16000:
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=16000)
        sr = 16000
    wav_tensor = torch.tensor(waveform, dtype=torch.float32, device=DEVICE).unsqueeze(0)
    with torch.no_grad():
        emb = encoder.encode_batch(wav_tensor).squeeze(0).squeeze(0)
    return emb.cpu().numpy()


def classify_embedding(emb: np.ndarray, threshold: float = 0.6) -> Tuple[str, float]:
    """用訓練好的分類器判定聲優，低於 threshold 返還 unknown。"""
    if not has_classifier or classifier is None:
        return "unknown", 0.0
    with torch.no_grad():
        feats = torch.tensor(emb, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        logits = classifier(feats)
        probs = F.softmax(logits, dim=1).squeeze(0)
        conf, idx = torch.max(probs, dim=0)
        conf_val = float(conf.cpu())
        label = label_mapping.get(int(idx), "unknown") if conf_val >= threshold else "unknown"
        return label, conf_val


def analyze_audio(audio_path: str) -> Dict[str, object]:
    audio_path = Path(audio_path)
    result = whisper_model.transcribe(str(audio_path), language="ja")
    segments: List[dict] = result.get("segments", []) or []
    waveform, sr = librosa.load(audio_path, sr=16000, mono=True)
    total_duration = float(librosa.get_duration(y=waveform, sr=sr))
    output_segments: List[dict] = []

    for seg in segments:
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        text = (seg.get("text") or "").strip()

        # 太短直接 unknown
        if (end - start) < 0.8:
            output_segments.append({"start": start, "end": end, "text": text, "speaker": "unknown"})
            continue

        start_idx = max(0, int(start * sr))
        end_idx = min(len(waveform), int(end * sr))
        if end_idx <= start_idx:
            end_idx = min(len(waveform), start_idx + sr)

        segment_audio = waveform[start_idx:end_idx]
        segment_audio = preprocess_segment(segment_audio, sr)
        emb = segment_to_embedding(segment_audio, sr)
        speaker, conf = classify_embedding(emb)

        output_segments.append({
            "start": start,
            "end": end,
            "text": text,
            "speaker": speaker,
            "confidence": conf,
        })

    return {"segments": output_segments, "duration": total_duration}
