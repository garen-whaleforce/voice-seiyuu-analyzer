# Voice Seiyuu Analyzer

以 Whisper + Resemblyzer 做四位聲優的合唱歌曲自動分析，取得每段歌詞的時間與推測的聲優。

## 在 WSL 啟動後端

```bash
cd ~/voice-seiyuu-analyzer
source .venv/bin/activate
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

## 準備聲優聲紋

1. 在 `data/ref_voices/` 下建立四個資料夾（資料夾名稱就是 speaker 名稱），例：`暁山瑞希`、`東雲繪名`、`宵崎奏`、`朝比奈真冬`。
2. 每個資料夾放入數個乾淨語音或 solo 歌的 `wav` 檔案。
3. 生成聲紋：

```bash
cd ~/voice-seiyuu-analyzer
source .venv/bin/activate
python scripts/build_profiles.py
```

完成後會產生 `data/speaker_profiles.npz`。

## 用 VS Code + Remote WSL

1. Windows 裝好 VS Code 與 Remote WSL extension。
2. 在 WSL：

```bash
cd ~/voice-seiyuu-analyzer
code .
```

3. 在 VS Code 中可安裝 GitHub Copilot 或其他 AI coding 外掛。
