from pathlib import Path

import librosa
import numpy as np
import torch
from speechbrain.pretrained import EncoderClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REF_DIR = DATA_DIR / "ref_voices"
PROFILE_PATH = DATA_DIR / "speaker_profiles.npz"

device = "cuda" if torch.cuda.is_available() else "cpu"
classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    run_opts={"device": device},
)


def embed_audio(waveform: np.ndarray, sr: int = 16000) -> np.ndarray:
    if sr != 16000:
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=16000)
    wav_tensor = torch.tensor(waveform, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = classifier.encode_batch(wav_tensor).squeeze(0).squeeze(0)
    return emb.cpu().numpy()


def build_profiles():
    profiles = {}
    for speaker_dir in sorted(REF_DIR.glob("*")):
        if not speaker_dir.is_dir():
            continue
        wav_files = sorted(speaker_dir.glob("*.wav"))
        if not wav_files:
            print(f"[build_profiles] No wav files found for speaker '{speaker_dir.name}'")
            continue

        embeddings = []
        for wav_path in wav_files:
            audio, sr = librosa.load(wav_path, sr=16000, mono=True)
            embeddings.append(embed_audio(audio, sr=sr))

        if embeddings:
            avg_embedding = np.mean(np.stack(embeddings, axis=0), axis=0)
            profiles[speaker_dir.name] = avg_embedding
            print(f"[build_profiles] Added speaker '{speaker_dir.name}' with {len(embeddings)} samples.")

    if not profiles:
        print("[build_profiles] No profiles generated. Please add wav files under data/ref_voices/<speaker>/")
        return

    PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(PROFILE_PATH, **profiles)
    print(f"[build_profiles] Saved {len(profiles)} speaker profiles to {PROFILE_PATH}")


if __name__ == "__main__":
    build_profiles()
