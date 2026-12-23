"""
XTTSv2 Audiobook Generator — supports <break time="Xs"/> SSML tags

Usage:
  python generate_audiobook.py --input the_forge.txt --output the_forge.wav
  python generate_audiobook.py --text "Short text..." --output out.wav
"""
import os
import re
import argparse
import subprocess
import time

os.environ["COQUI_TOS_AGREED"] = "1"

import numpy as np
import soundfile as sf
import torch
import pysbd
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts

MODEL_DIR = os.path.expanduser(
    "~/Library/Application Support/tts/tts_models--multilingual--multi-dataset--xtts_v2"
)
SAMPLE_RATE = 24000
MAX_CHUNK_CHARS = 200   # XTTS quality drops above ~250 chars
SENTENCE_SILENCE = 0.3  # default gap between sentences
PARA_SILENCE = 0.6      # default gap at paragraph breaks

# Matches  <break time="1.5s"/>  or  <break time='2s'/>
BREAK_RE = re.compile(r'<break\s+time=["\']?([\d.]+)s["\']?\s*/?>', re.IGNORECASE)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def load_model(device):
    print(f"Loading XTTS-v2 on {device}...")
    config = XttsConfig()
    config.load_json(os.path.join(MODEL_DIR, "config.json"))
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_dir=MODEL_DIR, eval=True)
    model.to(device)
    print("Model ready.\n")
    return model, config


# ---------------------------------------------------------------------------
# Script parsing
# ---------------------------------------------------------------------------

def parse_script(raw):
    """
    Turn raw script text into a flat list of dicts:
      {"type": "text",  "content": "sentence chunk"}
      {"type": "pause", "seconds": 1.5}

    Handles:
    - Outer [ ] brackets (stripped)
    - <break time="Xs"/> tags → explicit pauses
    - Double newlines → paragraph pauses
    - Single newlines → joined as spaces
    """
    # Strip outer brackets
    text = raw.strip()
    if text.startswith("["):
        text = text[1:]
    if text.endswith("]"):
        text = text[:-1]
    text = text.strip()

    # Split paragraphs first so we can insert paragraph pauses
    paragraphs = text.split("\n\n")
    segments = []

    for para_idx, para in enumerate(paragraphs):
        para = para.strip().replace("\n", " ")
        if not para:
            continue

        # Split on <break> tags, capturing durations
        parts = BREAK_RE.split(para)
        # parts: [text, duration, text, duration, ..., text]
        for i, part in enumerate(parts):
            if i % 2 == 0:
                chunk = part.strip()
                if chunk:
                    segments.append({"type": "text", "content": chunk})
            else:
                segments.append({"type": "pause", "seconds": float(part)})

        # Paragraph boundary (don't add after the very last paragraph)
        if para_idx < len(paragraphs) - 1:
            segments.append({"type": "pause", "seconds": PARA_SILENCE})

    return segments


def sentence_chunks(text, language="en"):
    """Split a text block into sentence-sized chunks (≤ MAX_CHUNK_CHARS)."""
    try:
        segmenter = pysbd.Segmenter(language=language, clean=False)
        sentences = segmenter.segment(text)
    except Exception:
        sentences = [text]

    chunks = []
    buffer = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if buffer and len(buffer) + 1 + len(sent) <= MAX_CHUNK_CHARS:
            buffer += " " + sent
        else:
            if buffer:
                chunks.append(buffer)
            if len(sent) > MAX_CHUNK_CHARS:
                chunks.extend(_split_long(sent))
                buffer = ""
            else:
                buffer = sent
    if buffer:
        chunks.append(buffer)
    return chunks


def _split_long(text):
    """Recursively split long sentences on clause boundaries."""
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]
    for delim in [", ", "; ", " — ", " - "]:
        positions = [m.start() for m in re.finditer(re.escape(delim), text)]
        if positions:
            mid = len(text) // 2
            best = min(positions, key=lambda p: abs(p - mid))
            left = text[: best + len(delim)].strip()
            right = text[best + len(delim) :].strip()
            return _split_long(left) + _split_long(right)
    return [text]  # can't split further


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------

def silence(seconds):
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


# ---------------------------------------------------------------------------
# Main generation
# ---------------------------------------------------------------------------

def generate(text, speaker_wav, output_path, language="en", device="cpu", resume_from=0):
    model, config = load_model(device)

    # Resolve pysbd language code
    pysbd_lang = language if language in pysbd.languages.LANGUAGE_CODES else "en"

    # Parse script into segments
    raw_segments = parse_script(text)

    # Expand text segments into sentence chunks, keeping pauses in place
    work = []  # list of {"type": "tts"/"pause", ...}
    for seg in raw_segments:
        if seg["type"] == "pause":
            work.append(seg)
        else:
            chunks = sentence_chunks(seg["content"], language=pysbd_lang)
            for j, chunk in enumerate(chunks):
                work.append({"type": "tts", "content": chunk})
                # Add inter-sentence silence after every chunk except before a pause
                work.append({"type": "pause", "seconds": SENTENCE_SILENCE})

    # Count TTS items for progress
    tts_items = [w for w in work if w["type"] == "tts"]
    total = len(tts_items)
    print(f"Text chunks to synthesize: {total}")
    print(f"Explicit <break> pauses in script: {sum(1 for s in raw_segments if s['type'] == 'pause')}\n")

    audio_parts = []
    tts_count = 0
    start_time = time.time()

    for item in work:
        if item["type"] == "pause":
            audio_parts.append(silence(item["seconds"]))
            continue

        if tts_count < resume_from:
            tts_count += 1
            continue

        elapsed = time.time() - start_time
        done = tts_count - resume_from + 1
        remaining = total - tts_count - 1
        eta = (elapsed / done * remaining) if done > 1 else 0
        pct = (tts_count + 1) / total * 100
        print(f"[{tts_count+1:>4}/{total}] ({pct:5.1f}%) ETA {eta/60:.1f}m  {item['content'][:80]}")

        outputs = model.synthesize(
            item["content"],
            config,
            speaker_wav=speaker_wav,
            gpt_cond_len=6,
            language=language,
        )
        audio_parts.append(outputs["wav"])
        tts_count += 1

    print(f"\nConcatenating audio...")
    final = np.concatenate(audio_parts)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    sf.write(output_path, final, SAMPLE_RATE)

    duration_min = len(final) / SAMPLE_RATE / 60
    total_time = (time.time() - start_time) / 60
    print(f"Done!  Audio: {duration_min:.1f} min  |  Render time: {total_time:.1f} min  |  Speed: {duration_min/total_time:.1f}x realtime")
    print(f"Saved WAV: {output_path}")

    # Convert to MP3 (192kbps) in the same folder
    mp3_path = os.path.splitext(output_path)[0] + ".mp3"
    print(f"Converting to MP3 → {mp3_path}")
    subprocess.run(
        ["ffmpeg", "-y", "-i", output_path, "-codec:a", "libmp3lame", "-b:a", "192k", mp3_path],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    mp3_size = os.path.getsize(mp3_path) / 1024 / 1024
    print(f"Saved MP3: {mp3_path}  ({mp3_size:.1f} MB)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="XTTSv2 Audiobook Generator")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="Inline text (supports <break> tags)")
    group.add_argument("--input", help="Path to .txt script file")
    parser.add_argument("--speaker_wav", default="reference_voice.wav")
    parser.add_argument("--output", default="output/output.wav")
    parser.add_argument("--language", default="en")
    parser.add_argument("--resume_from", type=int, default=0, help="Skip first N TTS chunks (resume after crash)")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()

    src = open(args.input, encoding="utf-8").read() if args.input else args.text

    generate(
        text=src,
        speaker_wav=args.speaker_wav,
        output_path=args.output,
        language=args.language,
        device=args.device,
        resume_from=args.resume_from,
    )
