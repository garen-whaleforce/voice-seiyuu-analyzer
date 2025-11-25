import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import yt_dlp

from pipeline import AUDIO_DIR, analyze_audio

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
DATA_DIR = BASE_DIR / "data"

app = FastAPI(title="Voice Seiyuu Analyzer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

AUDIO_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/audio", StaticFiles(directory=AUDIO_DIR), name="audio")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


class YoutubeRequest(BaseModel):
    url: str


def ensure_wav(input_path: Path, dest_path: Optional[Path] = None) -> Path:
    input_path = Path(input_path)
    output_path = dest_path or (AUDIO_DIR / f"{input_path.stem}.wav")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-ar",
        "16000",
        "-ac",
        "1",
        str(output_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return output_path


def download_youtube_to_wav(url: str, dest_wav: Path) -> Path:
    tmp_dir = AUDIO_DIR / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": str(tmp_dir / "%(id)s.%(ext)s"),
        "quiet": True,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        downloaded_path = Path(ydl.prepare_filename(info)).with_suffix(".wav")

    if not downloaded_path.exists():
        raise HTTPException(status_code=500, detail="Failed to download audio from YouTube")

    converted = ensure_wav(downloaded_path, dest_wav)
    try:
        downloaded_path.unlink()
    except OSError:
        pass
    return converted


@app.get("/", include_in_schema=False)
async def root():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(index_path)


@app.post("/api/analyze/upload")
async def analyze_upload(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    ext = Path(file.filename).suffix or ".bin"
    raw_path = AUDIO_DIR / f"upload_{uuid.uuid4().hex}{ext}"
    with raw_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    wav_path = ensure_wav(raw_path)
    if raw_path.exists() and raw_path != wav_path and raw_path.suffix.lower() != ".wav":
        raw_path.unlink()

    analysis = analyze_audio(wav_path)
    analysis["audio_url"] = f"/audio/{wav_path.name}"
    return analysis


@app.post("/api/analyze/youtube")
async def analyze_youtube(payload: YoutubeRequest):
    dest_wav = AUDIO_DIR / f"yt_{uuid.uuid4().hex}.wav"
    try:
        download_youtube_to_wav(payload.url, dest_wav)
    except HTTPException:
        raise
    except Exception as exc:  # pylint: disable=broad-except
        raise HTTPException(status_code=500, detail=f"Failed to download or convert audio: {exc}") from exc

    analysis = analyze_audio(dest_wav)
    analysis["audio_url"] = f"/audio/{dest_wav.name}"
    return analysis
