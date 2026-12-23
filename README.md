# XTTS audiobook generator

Turns a plain-text script into a narrated WAV and MP3, using the XTTS-v2 text-to-speech model and a short sample of the narrator's voice.

## What it does

- Splits long text into sentence-sized chunks, because XTTS quality drops on long inputs.
- Supports explicit pauses in the script with `<break time="1.5s"/>`.
- Adds natural gaps between sentences and paragraphs.
- Shows progress and an estimated time remaining.
- Runs on Apple Silicon (MPS) when available, otherwise on the CPU.
- Generates a whole folder of scripts in one go, skipping any that are already done.

## Setup

You need Python 3.11 (the version this was built with), [ffmpeg](https://ffmpeg.org/) and the XTTS-v2 model files. The script looks for the model in the macOS location `~/Library/Application Support/tts/tts_models--multilingual--multi-dataset--xtts_v2`. Change `MODEL_DIR` in `generate_audiobook.py` if yours is somewhere else.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

Add a voice sample as `reference_voice.wav`, then:

```bash
python generate_audiobook.py --input script.txt --output output/book.wav
```

To generate several books, put files named `Title Audiobook 002.txt` in `Audiobooks Scripts/` and pass the first and last number:

```bash
bash batch_generate.sh 2 20
```

## Before you use it

- Only clone a voice you own or have permission to use.
- The scripts set `COQUI_TOS_AGREED=1`, which accepts the XTTS-v2 model licence for you. Read that licence first, especially for commercial use.
