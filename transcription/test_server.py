from email.message import Message
from http import HTTPStatus
from io import BytesIO
from tempfile import TemporaryFile
import unittest
from unittest.mock import Mock
import wave

from transcription.server import UploadError, handle_transcription, read_upload


BOUNDARY = b"test-boundary"


def multipart_body(parts: list[tuple[str, bytes]]) -> bytes:
    body = bytearray()
    for name, value in parts:
        body.extend(b"--" + BOUNDARY + b"\r\n")
        body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        body.extend(value + b"\r\n")
    return bytes(body) + b"--" + BOUNDARY + b"--\r\n"


def headers_for(body: bytes) -> Message:
    headers = Message()
    headers["Content-Type"] = f"multipart/form-data; boundary={BOUNDARY.decode()}"
    headers["Content-Length"] = str(len(body))
    return headers


class UploadTest(unittest.TestCase):
    def test_streams_file_and_accepts_language_after_it(self):
        wav = b"audio bytes" * 20_000
        body = multipart_body([("file", wav), ("model", b"whisper-small"), ("language", b"zh")])
        read_sizes = []

        class RecordingStream(BytesIO):
            def read(self, size=-1):
                read_sizes.append(size)
                return super().read(size)

        with TemporaryFile() as audio:
            language = read_upload(headers_for(body), RecordingStream(body), audio, len(body))
            self.assertEqual(language, "zh")
            self.assertEqual(audio.read(), wav)
        self.assertGreater(sum(size > 0 for size in read_sizes), 1)
        self.assertTrue(all(0 <= size < len(body) for size in read_sizes))

    def test_rejects_large_request_before_reading_the_body(self):
        body = multipart_body([("file", b"audio bytes")])
        stream = BytesIO(body)
        with TemporaryFile() as audio, self.assertRaises(UploadError) as rejected:
            read_upload(headers_for(body), stream, audio, len(body) - 1)
        self.assertEqual(rejected.exception.status, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        self.assertEqual(stream.tell(), 0)

    def test_rejects_incomplete_multipart(self):
        body = multipart_body([("file", b"audio bytes")])[:-10]
        with TemporaryFile() as audio, self.assertRaisesRegex(UploadError, "Malformed multipart"):
            read_upload(headers_for(body), BytesIO(body), audio, len(body))

    def test_rejects_duplicate_fields(self):
        body = multipart_body([("file", b"audio bytes"), ("file", b"second file")])
        with TemporaryFile() as audio, self.assertRaisesRegex(UploadError, "duplicate form field"):
            read_upload(headers_for(body), BytesIO(body), audio, len(body))

    def test_invalid_language_does_not_load_whisper(self):
        wav = BytesIO()
        with wave.open(wav, "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(bytes(32000))
        body = multipart_body([("file", wav.getvalue()), ("language", b"zz")])
        handler = Mock(headers=headers_for(body), rfile=BytesIO(body))
        get_transcriber = Mock()
        handle_transcription(handler, get_transcriber, len(body))
        handler.send_response.assert_called_once_with(HTTPStatus.BAD_REQUEST)
        get_transcriber.assert_not_called()


if __name__ == "__main__":
    unittest.main()
