"""Serve LiteRT-LM embeddings and Whisper transcription on one HTTP listener."""

import argparse
from contextlib import suppress
from dataclasses import dataclass
from functools import cached_property
from http import HTTPStatus
import os
from pathlib import Path
import signal
from socket import SHUT_RDWR
from socketserver import ThreadingMixIn
from threading import Lock

from litert_lm_cli.commands.serve.openai_handler import OpenAIHandler
from litert_lm_cli.commands.serve.util import LiteRTLMServer

from transcription.server import (
    DEFAULT_MAX_UPLOAD_BYTES,
    LANGUAGES_ROUTE,
    ROUTE,
    handle_languages,
    handle_transcription,
    send_error,
)


@dataclass(frozen=True)
class TranscriptionSettings:
    model_path: Path
    threads: int = 4
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES

    @classmethod
    def from_environment(cls) -> "TranscriptionSettings":
        model_path = Path(
            os.environ.get("TRANSCRIPTION_MODEL_PATH", "/app/whisper/whisper-tiny.litertlm")
        )
        threads = int(os.environ.get("TRANSCRIPTION_THREADS", "4"))
        limit = int(os.environ.get("TRANSCRIPTION_MAX_UPLOAD_BYTES", str(DEFAULT_MAX_UPLOAD_BYTES)))
        if threads < 1 or limit < 1:
            raise ValueError("TRANSCRIPTION_THREADS and TRANSCRIPTION_MAX_UPLOAD_BYTES must be positive")
        return cls(model_path, threads, limit)


class CombinedHandler(OpenAIHandler):
    def do_GET(self) -> None:
        if self.path.split("?", 1)[0] == LANGUAGES_ROUTE:
            handle_languages(self)
            return
        super().do_GET()

    def do_POST(self) -> None:
        if self.path.split("?", 1)[0] != ROUTE:
            # Preserve serialized access to LiteRT-LM's shared engine caches.
            with self.server.litert_lm_lock:
                super().do_POST()
            return

        self.close_connection = True
        if not self.server.transcription_lock.acquire(blocking=False):
            send_error(self, HTTPStatus.TOO_MANY_REQUESTS, "A transcription is already running")
            return
        try:
            self.connection.settimeout(30)
            handle_transcription(
                self, lambda: self.server.whisper, self.server.transcription_settings.max_upload_bytes
            )
        finally:
            self.server.transcription_lock.release()


class CombinedServer(ThreadingMixIn, LiteRTLMServer):
    def __init__(self, address, transcription_settings: TranscriptionSettings):
        self.transcription_settings = transcription_settings
        self.transcription_lock = Lock()
        self.litert_lm_lock = Lock()
        self.connections = set()
        self.connections_lock = Lock()
        super().__init__(address, CombinedHandler)

    def get_request(self):
        request, address = super().get_request()
        with self.connections_lock:
            self.connections.add(request)
        return request, address

    def shutdown_request(self, request) -> None:
        with self.connections_lock:
            self.connections.discard(request)
        super().shutdown_request(request)

    def server_close(self) -> None:
        # Interrupt workers blocked on socket reads before ThreadingMixIn joins
        # them. Engine cleanup happens afterwards, when no worker can use it.
        with self.connections_lock:
            connections = tuple(self.connections)
        for connection in connections:
            with suppress(OSError):
                connection.shutdown(SHUT_RDWR)
        super().server_close()

    @cached_property
    def whisper(self):
        from transcription.whisper import WhisperTiny

        settings = self.transcription_settings
        return WhisperTiny(settings.model_path, settings.threads)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=9379, type=int)
    args = parser.parse_args()
    try:
        settings = TranscriptionSettings.from_environment()
    except ValueError as exc:
        parser.error(str(exc))

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    server = CombinedServer((args.host, args.port), settings)
    try:
        with server:
            print(f"Listening on {args.host}:{server.server_port}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.close_conversation()
        if server.litert_lm_engine is not None:
            server.litert_lm_engine.__exit__(None, None, None)
        if server.litert_lm_embedding_engine is not None:
            server.litert_lm_embedding_engine.close()


if __name__ == "__main__":
    main()
