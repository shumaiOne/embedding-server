# Whisper Tiny decoder development

The service loads the stateful INT8 Whisper Tiny `.litertlm` bundle through
LiteRT's Python interpreter and parses Whisper's native segment timestamp tokens.
It prefers quiet gaps between audio windows and trims quiet segment edges.

The [main README](../README.md#4-transcribe-audio-with-whisper-tiny) describes
the combined HTTP server. To run the decoder directly from the repository root:

```sh
uv venv --python 3.12 .venv
uv pip install -r transcription/requirements.txt
curl -fL -o /tmp/whisper-tiny-stateful.litertlm \
  https://huggingface.co/litert-community/whisper-tiny/resolve/9d0bc311c487b282cd37dc846a0a75624e0bcd74/whisper_tiny_30s_i8_stateful.litertlm
.venv/bin/python -m transcription.server \
  --model /tmp/whisper-tiny-stateful.litertlm --audio audio.wav
```

Run the unit tests with `.venv/bin/python -m unittest discover -s transcription`.
