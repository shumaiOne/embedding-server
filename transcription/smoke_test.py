"""Exercise both endpoints against an isolated container with real audio."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection
from io import BytesIO
import json
from pathlib import Path
import socket
import subprocess
import sys
from threading import Event
from time import monotonic, sleep
import wave

import test_client


ROUTE = "/v1/audio/transcriptions"
BOUNDARY = "transcription-smoke-test"


def upload(audio, size, language=None, sent=None):
    prefix = b""
    if language is not None:
        prefix = (
            f"--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"language\""
            f"\r\n\r\n{language}\r\n"
        ).encode()
    prefix += (
        f"--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\""
        "\r\nContent-Type: audio/wav\r\n\r\n"
    ).encode()
    suffix = f"\r\n--{BOUNDARY}--\r\n".encode()
    conn = HTTPConnection("127.0.0.1", 9379, timeout=300)
    try:
        conn.putrequest("POST", ROUTE)
        conn.putheader("Content-Type", f"multipart/form-data; boundary={BOUNDARY}")
        conn.putheader("Content-Length", str(len(prefix) + size + len(suffix)))
        conn.endheaders()
        conn.send(prefix)
        try:
            while chunk := audio.read(65536):
                conn.send(chunk)
            conn.send(suffix)
        except (BrokenPipeError, ConnectionResetError):
            if sent is not None:
                raise
        if sent is not None:
            sent.set()
        response = conn.getresponse()
        return response.status, json.load(response)
    finally:
        conn.close()


def upload_file(path: Path, language=None, sent=None):
    with path.open("rb") as audio:
        return upload(audio, path.stat().st_size, language, sent)


def check_segments(status, result, language, duration=None):
    assert status == 200 and result["language"] == language, (status, result)
    assert result["text"] and result["segments"], result
    previous_end = 0
    for segment in result["segments"]:
        assert previous_end <= segment["start"] < segment["end"] and segment["text"], segment
        previous_end = segment["end"]
    if duration is not None:
        assert previous_end <= duration + 0.001


@contextmanager
def running_server():
    process = subprocess.Popen([sys.executable, "-m", "serve"])
    idle_connection = None
    try:
        for _ in range(100):
            assert process.poll() is None, "Server exited during startup"
            try:
                model = test_client.test_models()
                break
            except OSError:
                sleep(0.1)
        else:
            raise RuntimeError("Server did not become ready")
        yield model
        idle_connection = socket.create_connection(("127.0.0.1", 9379), timeout=5)
        test_client.test_models()
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise
        finally:
            if idle_connection is not None:
                idle_connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speech", required=True, type=Path)
    parser.add_argument("--long", required=True, type=Path)
    parser.add_argument("--long-language", default="en")
    parser.add_argument("--mandarin", type=Path)
    args = parser.parse_args()

    with running_server() as model:
        supported = test_client.make_request("/v1/audio/transcriptions/languages")
        assert supported["model"] == "whisper-small"
        languages = supported["languages"]
        names_by_code = {entry["code"]: entry["name"] for entry in languages}
        assert len(languages) == len(names_by_code) == 99
        assert names_by_code["en"] == "English" and names_by_code["zh"] == "Chinese"

        with ThreadPoolExecutor(max_workers=1) as tasks:
            # Warm both runtimes and run the existing embeddings regression tests.
            check_segments(*upload_file(args.speech), "en")
            test_client.test_text_embedding(model)
            test_client.test_image_embedding(model)
            # Shumai sends a video's frames together to obtain one embedding.
            test_client.test_image_embedding(model, frame_count=10)
            test_client.test_dimension_truncation(model)
            check_segments(*upload_file(args.speech, "en"), "en")
            if args.mandarin is not None:
                check_segments(*upload_file(args.mandarin), "zh")

            silent = BytesIO()
            with wave.open(silent, "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(bytes(32000))
            silent.seek(0)
            assert upload(silent, len(silent.getbuffer())) == (
                200, {"text": "", "language": None, "segments": []}
            )
            assert upload(BytesIO(b"invalid"), 7)[0] == 400
            assert upload(BytesIO(), 128 * 1024 * 1024)[0] == 413

            started = monotonic()
            test_client.test_text_embedding(model)
            print(f"Idle embedding elapsed: {monotonic() - started:.3f} s", flush=True)
            sent = Event()
            long_request = tasks.submit(upload_file, args.long, args.long_language, sent)
            assert sent.wait(timeout=30), "Long upload did not complete"
            assert upload(BytesIO(b"invalid"), 7)[0] == 429
            started = monotonic()
            test_client.test_text_embedding(model)
            assert not long_request.done(), "Transcription completed before the embedding response"
            print(f"Concurrent embedding elapsed: {monotonic() - started:.3f} s", flush=True)
            status, result = long_request.result()
            with wave.open(str(args.long), "rb") as audio:
                duration = audio.getnframes() / audio.getframerate()
            check_segments(status, result, args.long_language, duration)
            assert result["segments"][-1]["end"] >= duration - 12, "Missing final speech"
    print("Offline combined server smoke test passed.", flush=True)


if __name__ == "__main__":
    main()
