"""HTTP request handling and a local CLI for Whisper Tiny transcription."""

import argparse
from http import HTTPStatus
import json
import logging
from pathlib import Path
from tempfile import TemporaryFile

from multipart import MultipartError, MultipartSegment, PushMultipartParser

from .languages import WHISPER_TINY_LANGUAGES


ROUTE = "/v1/audio/transcriptions"
LANGUAGES_ROUTE = f"{ROUTE}/languages"
MODEL = "whisper-tiny"
DEFAULT_MAX_UPLOAD_BYTES = 128 * 1024 * 1024
FORM_FIELDS = {"file", "model", "language", "response_format", "timestamp_granularities[]"}


class UploadError(ValueError):
    def __init__(self, message: str, status: HTTPStatus = HTTPStatus.BAD_REQUEST):
        super().__init__(message)
        self.status = status


def read_upload(headers, stream, audio_file, max_upload_bytes: int) -> str | None:
    lengths = headers.get_all("Content-Length", [])
    if headers.get("Transfer-Encoding") or len(lengths) > 1:
        raise UploadError("Expected one Content-Length and no Transfer-Encoding")
    if not lengths:
        raise UploadError("Content-Length is required", HTTPStatus.LENGTH_REQUIRED)
    if not lengths[0].isascii() or not lengths[0].isdecimal():
        raise UploadError("Invalid Content-Length")
    try:
        length = int(lengths[0])
    except ValueError as exc:
        raise UploadError("Invalid Content-Length") from exc
    if length == 0:
        raise UploadError("Expected a request body")
    if length > max_upload_bytes:
        raise UploadError(
            f"Request exceeds the {max_upload_bytes}-byte upload limit",
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
        )

    boundary = headers.get_param("boundary")
    if headers.get_content_type() != "multipart/form-data" or not isinstance(boundary, str):
        raise UploadError("Expected multipart/form-data with a boundary")

    fields = {}
    seen = set()
    field_name = None
    field_data = bytearray()
    remaining = length

    def read_chunk(size: int) -> bytes:
        nonlocal remaining
        chunk = stream.read(size)
        remaining -= len(chunk)
        return chunk

    try:
        with PushMultipartParser(
            boundary, content_length=length, max_segment_count=len(FORM_FIELDS), strict=True
        ) as parser:
            for event in parser.parse_blocking(read_chunk):
                if isinstance(event, MultipartSegment):
                    field_name = event.name
                    if field_name not in FORM_FIELDS or field_name in seen:
                        raise UploadError(f"Unexpected or duplicate form field: {field_name!r}")
                    seen.add(field_name)
                    field_data.clear()
                elif event is None:
                    if field_name != "file":
                        fields[field_name] = field_data.decode("utf-8")
                elif field_name == "file":
                    audio_file.write(event)
                else:
                    if len(field_data) + len(event) > 128:
                        raise UploadError(f"Form field {field_name!r} exceeds 128 bytes")
                    field_data.extend(event)
    except (MultipartError, UnicodeError) as exc:
        raise UploadError("Malformed multipart upload") from exc

    if remaining:
        raise UploadError("Incomplete request body")
    if not audio_file.tell():
        raise UploadError("Missing audio file")
    if fields.get("model", MODEL) != MODEL:
        raise UploadError(f"Expected model {MODEL}")
    if fields.get("response_format", "json") not in ("json", "verbose_json"):
        raise UploadError("Expected response_format json or verbose_json")
    if fields.get("timestamp_granularities[]", "segment") != "segment":
        raise UploadError("Expected timestamp_granularities[] segment")
    audio_file.seek(0)
    return fields.get("language")


def send_json(handler, status: HTTPStatus, payload: dict) -> None:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def send_error(handler, status: HTTPStatus, message: str) -> None:
    send_json(handler, status, {"error": {"message": message}})


def handle_languages(handler) -> None:
    languages = [
        {"code": code, "name": name}
        for code, name in sorted(WHISPER_TINY_LANGUAGES.items(), key=lambda entry: entry[1])
    ]
    send_json(handler, HTTPStatus.OK, {"model": MODEL, "languages": languages})


def handle_transcription(handler, get_transcriber, max_upload_bytes: int) -> None:
    try:
        with TemporaryFile() as upload:
            language = read_upload(handler.headers, handler.rfile, upload, max_upload_bytes)
            from .whisper import TranscriptionInputError, normalize_language, open_wav

            try:
                if language is not None:
                    language = normalize_language(language)
                with open_wav(upload) as audio:
                    result = get_transcriber().transcribe(audio, language)
            except TranscriptionInputError as exc:
                raise UploadError(str(exc)) from exc
    except UploadError as exc:
        send_error(handler, exc.status, str(exc))
    except TimeoutError:
        send_error(handler, HTTPStatus.REQUEST_TIMEOUT, "Audio upload timed out")
    except (BrokenPipeError, ConnectionResetError):
        return
    except Exception:
        logging.exception("Whisper inference failed")
        send_error(handler, HTTPStatus.INTERNAL_SERVER_ERROR, "Whisper inference failed")
    else:
        send_json(handler, HTTPStatus.OK, result)


def main() -> None:
    from .whisper import WhisperTiny, open_wav

    parser = argparse.ArgumentParser(description="Transcribe a WAV file with Whisper Tiny")
    parser.add_argument("--model", type=Path, required=True, help="Stateful Whisper Tiny .litertlm")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--language", help="Override the detected language")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    transcriber = WhisperTiny(args.model, args.threads)
    with args.audio.open("rb") as stream, open_wav(stream) as audio:
        print(json.dumps(transcriber.transcribe(audio, args.language), ensure_ascii=False))


if __name__ == "__main__":
    main()
