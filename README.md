# LiteRT-LM Embedding Server (EmbeddingGemma 2 740M)

A Docker image providing an OpenAI-compatible HTTP API (`/v1/embeddings`) for multimodal text and image embeddings powered by Google AI Edge's **LiteRT-LM** and **EmbeddingGemma 2 740M**.

The image also serves **Whisper Small** transcription with segment timestamps on the same HTTP server. Both model bundles are included in the image for offline use.

---

## Features

- **Omnimodal Embedding Backbone**: Powered by `EmbeddingGemma 2 740M` with unified 768-dimensional vector space across text and image.
- **OpenAI-Compatible API**: Implements standard `/v1/models` and `/v1/embeddings` endpoints.
- **Multimodal Inputs**: Supports text prompts and image base64 data URIs (`data:image/jpeg;base64,...`).
- **Offline Capable**: Model package is pre-baked into the image; runs with `--network none`.
- **Matryoshka Representation Learning (MRL)**: Supports custom dimension truncation (e.g. `dimensions: 256`, `512`, `768`).
- **Lightweight & Fast**: Built with `uv` in a multi-stage Docker build, producing a minimal Python 3.14 Debian slim runtime.

---

## Quickstart

### Running with Docker

```bash
docker run -d \
  --name litert-embedding \
  -p 9379:9379 \
  shumaione/embedding-server:latest
```

*Aliyun ACR Mirror:*
```bash
docker run -d \
  --name litert-embedding \
  -p 9379:9379 \
  crpi-000nkafzu6xvpwsc.cn-hongkong.personal.cr.aliyuncs.com/shumai-one/embedding-server:latest
```

---

### Building from Source (Optional)

You can also build the Docker image locally from source:

```bash
docker build -t shumaione/embedding-server:latest .
```

*(Optional build args: `MODEL_REPO`, `MODEL_FILE`, `MODEL_ID` to use other variants such as `embeddinggemma-2-text-vision-440m-litert-lm`).*

---

## API Usage Examples

The server runs by default on port `9379`.

### 1. Check Available Models

```bash
curl http://localhost:9379/v1/models
```

Output:
```json
{
  "object": "list",
  "data": [
    {
      "id": "embeddinggemma-2-740m",
      "object": "model",
      "owned_by": "litert-lm"
    },
    {
      "id": "embeddinggemma-2",
      "object": "model",
      "owned_by": "litert-lm"
    }
  ]
}
```

### 2. Generate Text Embedding

```bash
curl -X POST http://localhost:9379/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "embeddinggemma-2-740m",
    "input": "task: search result | text: LiteRT-LM enables on-device LLM inference."
  }'
```

### 3. Generate Image Embedding (Base64)

Pass images formatted as standard OpenAI multimodal image content parts:

```bash
curl -X POST http://localhost:9379/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "embeddinggemma-2-740m",
    "input": [
      {
        "type": "image_url",
        "image_url": {
          "url": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////////////////////////////////////////////////////////wgALCAABAAEBAREA/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxA="
        }
      }
    ]
  }'
```

### 4. Transcribe audio with Whisper Small

The endpoint is available on port `9379`. The server loads the Whisper model
on the first valid transcription request and reuses it for later requests.

Extract mono 16 kHz PCM16 WAV audio from the video, then send it as a multipart
upload:

```bash
ffmpeg -i input.mp4 -vn -ac 1 -ar 16000 -c:a pcm_s16le audio.wav
curl -fsS http://localhost:9379/v1/audio/transcriptions \
  -F file=@audio.wav -F model=whisper-small -F response_format=verbose_json
```

The server detects the spoken language. To override detection, add
`-F language=zh` or another Whisper language code. The response returns
segment start and end times in seconds from the first sample of the uploaded
audio. If the audio track starts at an offset in the video, account for that
offset when extracting the WAV or seeking in the video.

```json
{
  "text": "Have a wonderful day!",
  "language": "en",
  "segments": [{"start": 4.18, "end": 5.68, "text": "Have a wonderful day!"}]
}
```

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `TRANSCRIPTION_THREADS` | `4` | CPU threads for Whisper inference. |
| `TRANSCRIPTION_MAX_UPLOAD_BYTES` | `134217728` | Maximum multipart body size, including form fields. |

An upload uses one transcription slot from the time the server starts reading
it. Another transcription request receives HTTP `429` while that slot is busy.
The server can still handle embeddings and model-list requests. Segment timings
are approximate, and Whisper Small can repeat or misrecognize speech.

#### List transcription languages

```bash
curl -fsS http://localhost:9379/v1/audio/transcriptions/languages
```

The response contains the model ID and all 99 supported languages, sorted by
English name. Each entry has a `code` and a `name`, for example
`{"code":"zh","name":"Chinese"}`. Pass the selected code as the multipart
`language` field. Omit the field for automatic language detection. The endpoint
returns the list without loading Whisper.

---

## Automated Testing

Run the included test suite against the running container:

```bash
python3 test_client.py
```

Run the WAV, windowing, and streaming upload tests with
`python3 -m unittest discover -s transcription` after installing
[`transcription/requirements.txt`](transcription/requirements.txt).

---

## License

This project is licensed under the [MIT License](LICENSE).
