#!/bin/bash
# Batch audiobook generator
# Usage: bash batch_generate.sh 2 20
# Generates books FROM to TO (inclusive) from "Audiobooks Scripts/" folder

set -e

SCRIPTS_DIR="$(dirname "$0")/Audiobooks Scripts"
OUTPUT_DIR="$(dirname "$0")/output"
VENV="$(dirname "$0")/venv/bin/activate"
LOG="$(dirname "$0")/batch_progress.log"
SPEAKER_WAV="$(dirname "$0")/reference_voice.wav"

FROM=${1:-2}
TO=${2:-20}

source "$VENV"
export COQUI_TOS_AGREED=1

mkdir -p "$OUTPUT_DIR"

echo "=======================================" | tee -a "$LOG"
echo "Batch started: $(date)" | tee -a "$LOG"
echo "Books: $FROM to $TO" | tee -a "$LOG"
echo "=======================================" | tee -a "$LOG"

for num in $(seq -w "$FROM" "$TO"); do
  # Find the file matching this number
  FILE=$(ls "$SCRIPTS_DIR" | grep "Audiobook $(printf '%03d' $((10#$num))).txt" || true)
  if [ -z "$FILE" ]; then
    echo "[SKIP] No script found for book $num" | tee -a "$LOG"
    continue
  fi

  # Derive clean title (strip " Audiobook NNN.txt")
  TITLE=$(echo "$FILE" | sed 's/ Audiobook [0-9]*\.txt$//')
  WAV_OUT="$OUTPUT_DIR/$TITLE.wav"
  MP3_OUT="$OUTPUT_DIR/$TITLE.mp3"

  if [ -f "$MP3_OUT" ]; then
    echo "[SKIP] Already exists: $TITLE" | tee -a "$LOG"
    continue
  fi

  echo "" | tee -a "$LOG"
  echo "---" | tee -a "$LOG"
  echo "[START] Book $num: $TITLE  ($(date))" | tee -a "$LOG"

  python3 "$(dirname "$0")/generate_audiobook.py" \
    --input "$SCRIPTS_DIR/$FILE" \
    --output "$WAV_OUT" \
    --speaker_wav "$SPEAKER_WAV" \
    2>&1 | grep -v "UserWarning\|pkg_resources\|import pkg_resources\|Migrat\|0it\|one-time\|filecache\|stft\|attention mask" \
    | tee -a "$LOG"

  echo "[DONE]  Book $num: $TITLE  ($(date))" | tee -a "$LOG"
done

echo "" | tee -a "$LOG"
echo "=======================================" | tee -a "$LOG"
echo "Batch complete: $(date)" | tee -a "$LOG"
echo "=======================================" | tee -a "$LOG"
