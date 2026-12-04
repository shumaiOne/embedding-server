# Whisper Small decoder development

The service loads the stateful INT8 Whisper Small `.litertlm` bundle through
LiteRT's Python interpreter and parses Whisper's native segment timestamp tokens.
It prefers quiet gaps between audio windows and trims quiet segment edges.

The [main README](../README.md#4-transcribe-audio-with-whisper-small) describes
the combined HTTP server. To run the decoder directly from the repository root:

```sh
uv venv --python 3.12 .venv
uv pip install -r transcription/requirements.txt
curl -fL -o /tmp/whisper-small-i8.litertlm \
  https://github.com/shumaiOne/embedding-server/releases/download/models-whisper-small-v1/whisper-small-i8.litertlm
.venv/bin/python -m transcription.server \
  --model /tmp/whisper-small-i8.litertlm --audio audio.wav
```

Run the unit tests with `.venv/bin/python -m unittest discover -s transcription`.
