"""Batch transcription with the LiteRT-LM stateful Whisper bundle."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
import tempfile
import tomllib
from typing import BinaryIO
import wave
import zlib

from ai_edge_litert.interpreter import Interpreter
from litert_lm_builder import litertlm_builder
import numpy as np
from tokenizers import Tokenizer

from .languages import WHISPER_LANGUAGES


SAMPLE_RATE = 16_000
WINDOW_MS = 30_000
WINDOW_SAMPLES = SAMPLE_RATE * 30
TIMESTAMP_STEP_MS = 20
SEAM_LOOKBACK_MS = 1_000
QUIET_SEAM_SEARCH_MS = 5_000
QUIET_SEAM_MS = 300
MAX_DECODER_STEPS = 256
QUIET_FRAME_RMS = 0.005
FRAME_SAMPLES = SAMPLE_RATE * TIMESTAMP_STEP_MS // 1000


@dataclass(frozen=True)
class Segment:
    start_ms: int
    end_ms: int | None
    text: str


class TranscriptionInputError(ValueError):
    """The uploaded audio or language hint is invalid."""


def normalize_language(language: str) -> str:
    code = language.strip().lower().replace("_", "-").split("-")[0]
    if code not in WHISPER_LANGUAGES:
        raise TranscriptionInputError(f"Unsupported Whisper language: {language!r}")
    return code


@contextmanager
def open_wav(stream: BinaryIO) -> Iterator[wave.Wave_read]:
    audio = None
    try:
        try:
            audio = wave.open(stream, "rb")
            audio_format = (audio.getframerate(), audio.getnchannels(), audio.getsampwidth())
            if audio_format != (SAMPLE_RATE, 1, 2):
                raise TranscriptionInputError("Expected a 16 kHz mono PCM16 WAV file")
            if audio.getnframes() == 0:
                raise TranscriptionInputError("WAV data is empty")
            audio.setpos(audio.getnframes() - 1)
            if len(audio.readframes(1)) != 2:
                raise TranscriptionInputError("WAV data is truncated")
            audio.rewind()
        except (EOFError, RuntimeError, wave.Error) as exc:
            raise TranscriptionInputError("Expected a readable WAV file") from exc
        yield audio
    finally:
        if audio is not None:
            audio.close()


def read_window(audio: wave.Wave_read, offset: int, num_frames: int) -> np.ndarray:
    audio.setpos(offset)
    frames = audio.readframes(num_frames)
    if len(frames) != num_frames * 2:
        raise TranscriptionInputError("WAV data is truncated")
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768


def slaney_mel_filters() -> np.ndarray:
    # Whisper uses 80 area-normalized Slaney bands over a 400-point FFT.
    fft_freqs = np.fft.rfftfreq(400, 1 / SAMPLE_RATE)
    log_step = math.log(6.4) / 27
    max_mel = 15 + math.log(8) / log_step
    mels = np.linspace(0, max_mel, 82)
    hz = np.where(mels < 15, mels * 200 / 3, 1000 * np.exp(log_step * (mels - 15)))
    widths = np.diff(hz)
    rising = (fft_freqs - hz[:-2, None]) / widths[:-1, None]
    falling = (hz[2:, None] - fft_freqs) / widths[1:, None]
    triangles = np.maximum(0, np.minimum(rising, falling))
    return (triangles * (2 / (hz[2:] - hz[:-2]))[:, None]).astype(np.float32)


def log_mel(audio: np.ndarray, filters: np.ndarray) -> np.ndarray:
    padded = np.pad(audio, (0, WINDOW_SAMPLES - len(audio)))
    centered = np.pad(padded, 200, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(centered, 400)[::160][:-1]
    spectrum = np.fft.rfft(frames * np.hanning(401)[:-1]).astype(np.complex64)
    mel = filters @ (np.abs(spectrum) ** 2).T
    log_spec = np.log10(np.maximum(mel, 1e-10))
    return ((np.maximum(log_spec, log_spec.max() - 4.0) + 4.0) / 4.0)[None, ...]


def logsumexp(scores: np.ndarray) -> float:
    maximum = float(scores.max())
    if maximum == -math.inf:
        return maximum
    return maximum + math.log(float(np.exp(scores - maximum).sum()))


def quiet_frames(audio: np.ndarray) -> np.ndarray:
    num_frames = len(audio) // FRAME_SAMPLES
    frames = audio[:num_frames * FRAME_SAMPLES].reshape(-1, FRAME_SAMPLES)
    return np.mean(frames ** 2, axis=1) <= QUIET_FRAME_RMS ** 2


def quiet_split_ms(window: np.ndarray) -> int | None:
    # Prefer a quiet cut near the end of a full window so the next one can
    # decode a boundary utterance from the beginning.
    search_start_ms = WINDOW_MS - QUIET_SEAM_SEARCH_MS
    quiet = quiet_frames(window[search_start_ms * SAMPLE_RATE // 1000:])
    gap_frames = QUIET_SEAM_MS // TIMESTAMP_STEP_MS
    consecutive = np.convolve(quiet, np.ones(gap_frames, dtype=np.int32), mode="valid")
    gaps = np.flatnonzero(consecutive == gap_frames)
    if gaps.size == 0:
        return None
    return search_start_ms + (int(gaps[-1]) + gap_frames // 2) * TIMESTAMP_STEP_MS


def trim_quiet_edges(audio: np.ndarray, start_ms: int, end_ms: int) -> tuple[int, int]:
    # Whisper can place its first boundary at zero even after seconds of silence.
    start_sample = start_ms * SAMPLE_RATE // 1000
    end_sample = end_ms * SAMPLE_RATE // 1000
    audible = np.flatnonzero(~quiet_frames(audio[start_sample:end_sample]))
    if audible.size == 0:
        return start_ms, end_ms
    start = start_ms + int(audible[0]) * TIMESTAMP_STEP_MS
    audible_end = start_ms + (int(audible[-1]) + 1) * TIMESTAMP_STEP_MS
    return start, audible_end if end_ms - audible_end >= TIMESTAMP_STEP_MS else end_ms


def choose_segments(
    segments: list[Segment], duration_ms: int, final: bool
) -> tuple[list[Segment], int]:
    """Commit complete segments and choose where to resume decoding."""
    resume_ms = duration_ms
    if not final:
        resume_ms -= SEAM_LOOKBACK_MS
        for segment in segments:
            if segment.end_ms is not None and segment.end_ms <= resume_ms:
                continue
            if segment.start_ms >= SEAM_LOOKBACK_MS:
                # Re-decode the whole utterance if it reaches the edge.
                resume_ms = min(resume_ms, segment.start_ms)
            else:
                # A nearly full-window utterance must still advance the cursor.
                resume_ms = segment.end_ms or duration_ms
            break

    committed = []
    for segment in segments:
        end_ms = segment.end_ms
        if end_ms is None and resume_ms == duration_ms:
            end_ms = duration_ms
        if end_ms is not None and segment.start_ms < end_ms <= resume_ms:
            committed.append(Segment(segment.start_ms, end_ms, segment.text))
    return committed, resume_ms


class Whisper:
    def __init__(self, bundle_path: Path, threads: int):
        # Load the graph and tokenizer from a LiteRT-LM stateful Whisper bundle.
        with tempfile.TemporaryDirectory(prefix="whisper-") as directory:
            manifest = Path(litertlm_builder.unpack(str(bundle_path), directory))
            sections = {
                row["section_type"]: manifest.parent / row["data_path"]
                for row in tomllib.loads(manifest.read_text())["section"]
            }
            compressed = sections["HF_Tokenizer"].read_bytes()
            # LiteRT-LM stores the uncompressed length in a uint64 prefix.
            tokenizer_json = zlib.decompress(compressed[8:])
            self.tokenizer = Tokenizer.from_str(tokenizer_json.decode("utf-8"))
            self.runtime = Interpreter(
                model_content=sections["TFLiteModel"].read_bytes(), num_threads=threads
            )
        self.encode = self.runtime.get_signature_runner("encode")
        self.decode = self.runtime.get_signature_runner("decode")
        inputs = self.decode.get_input_details()
        outputs = self.decode.get_output_details()
        state_count = len(inputs) - 2
        if (
            tuple(self.encode.get_input_details()["args_0"]["shape"]) != (1, 80, 3000)
            or tuple(outputs["output_0"]["shape"]) != (1, 1, 51865)
            or state_count < 3
            or state_count % 2 == 0
            or set(inputs) != {f"args_{index}" for index in range(state_count + 2)}
            or set(outputs) != {f"output_{index}" for index in range(state_count + 1)}
            or int(inputs["args_3"]["shape"][2]) < MAX_DECODER_STEPS
        ):
            raise ValueError("Expected a stateful Whisper encoder and decoder")
        for index in range(1, state_count + 1):
            in_info = inputs[f"args_{index + 1}"]
            out_info = outputs[f"output_{index}"]
            if (
                tuple(in_info["shape"]) != tuple(out_info["shape"])
                or in_info["dtype"] != out_info["dtype"]
            ):
                raise ValueError("Mismatched stateful Whisper decoder cache tensors")
        self.state_mapping = tuple(
            (f"args_{index + 1}", f"output_{index}") for index in range(1, state_count + 1)
        )
        self.initial_state = {
            name: np.zeros(info["shape"], dtype=info["dtype"])
            for name, info in inputs.items()
            if name not in ("args_0", "args_1")
        }
        self.sot = self.tokenizer.token_to_id("<|startoftranscript|>")
        self.transcribe_token = self.tokenizer.token_to_id("<|transcribe|>")
        self.eot = self.tokenizer.token_to_id("<|endoftext|>")
        self.no_speech = self.tokenizer.token_to_id("<|nocaptions|>")
        self.timestamp_begin = self.tokenizer.token_to_id("<|0.00|>")
        self.filters = slaney_mel_filters()

    def language_token(self, language: str) -> int:
        code = normalize_language(language)
        token = self.tokenizer.token_to_id(f"<|{code}|>")
        if token is None or not self.sot < token < self.transcribe_token - 1:
            raise TranscriptionInputError(f"Unsupported Whisper language: {language!r}")
        return token

    def decoder_step(
        self, token: int, encoded: np.ndarray, state: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        token_input = np.array([[token]], dtype=np.int32)
        decoded = self.decode(args_0=encoded, args_1=token_input, **state)
        next_state = {arg: decoded[out] for arg, out in self.state_mapping}
        return decoded["output_0"][0, 0], next_state

    def language_scores(self, window: np.ndarray) -> np.ndarray | None:
        if np.max(np.abs(window)) < 1e-4:
            return None
        encoded = self.encode(args_0=log_mel(window, self.filters))["output_0"]
        logits, _ = self.decoder_step(self.sot, encoded, self.initial_state)
        speech_probability = 1 - math.exp(float(logits[self.no_speech]) - logsumexp(logits))
        if speech_probability < 0.4:
            return None
        languages = logits[self.sot + 1:self.transcribe_token - 1]
        return speech_probability * np.exp(languages - logsumexp(languages))

    def detect_language(self, audio: wave.Wave_read) -> int | None:
        # Sample across the recording so a silent intro or music doesn't
        # determine the prompt for every window.
        sample_frames = min(audio.getnframes(), 12 * SAMPLE_RATE)
        max_offset = audio.getnframes() - sample_frames
        offsets = {max_offset * i // 4 for i in range(5)}
        scores = []
        for offset in sorted(offsets):
            sample_scores = self.language_scores(read_window(audio, offset, sample_frames))
            if sample_scores is not None:
                scores.append(sample_scores)
        if scores:
            return self.sot + 1 + int(np.sum(scores, axis=0).argmax())

        # A short clip of speech may fall between all five samples.
        for offset in range(0, audio.getnframes(), sample_frames):
            if offset in offsets:
                continue
            frames = min(sample_frames, audio.getnframes() - offset)
            scores_at_offset = self.language_scores(read_window(audio, offset, frames))
            if scores_at_offset is not None:
                return self.sot + 1 + int(scores_at_offset.argmax())
        return None

    def decode_window(self, audio: np.ndarray, language_token: int) -> list[Segment]:
        if np.max(np.abs(audio)) < 1e-4:
            return []

        encoded = self.encode(args_0=log_mel(audio, self.filters))["output_0"]
        state = self.initial_state

        def step(token: int) -> np.ndarray:
            nonlocal state
            logits, state = self.decoder_step(token, encoded, state)
            return logits

        logits = step(self.sot)
        no_speech_probability = math.exp(float(logits[self.no_speech]) - logsumexp(logits))
        step(language_token)
        logits = step(self.transcribe_token)

        duration_ms = len(audio) * 1000 // SAMPLE_RATE
        segments = []
        start_ms = None
        last_boundary = self.timestamp_begin
        text_ids: list[int] = []
        logprobs: list[float] = []
        for index in range(MAX_DECODER_STEPS - 3):
            scores = logits.copy()
            scores[self.eot + 1:self.timestamp_begin] = -np.inf
            if start_ms is None:
                # A segment starts with a timestamp. After a close, EOS is also valid.
                scores[:self.eot] = -np.inf
                scores[self.timestamp_begin:last_boundary] = -np.inf
                if index == 0:
                    scores[self.eot] = -np.inf
            elif not text_ids:
                scores[self.timestamp_begin:] = -np.inf
            else:
                # Start and end tokens must describe an interval of positive length.
                scores[self.timestamp_begin:last_boundary + 1] = -np.inf

            timestamp_scores = scores[self.timestamp_begin:]
            ordinary_scores = scores[:self.timestamp_begin]
            normalizer = logsumexp(scores)
            if logsumexp(timestamp_scores) > ordinary_scores.max():
                ordinary_scores[:] = -np.inf
            token = int(scores.argmax())
            logprobs.append(float(scores[token]) - normalizer)

            if token == self.eot:
                break
            if token >= self.timestamp_begin:
                timestamp_ms = (token - self.timestamp_begin) * TIMESTAMP_STEP_MS
                if start_ms is None:
                    if timestamp_ms >= duration_ms:
                        break
                    start_ms = timestamp_ms
                else:
                    text = self.tokenizer.decode(text_ids).strip()
                    if text:
                        segments.append(Segment(start_ms, min(timestamp_ms, duration_ms), text))
                    text_ids.clear()
                    start_ms = None
                    if timestamp_ms >= duration_ms:
                        break
                last_boundary = token
            else:
                text_ids.append(token)
            logits = step(token)

        if no_speech_probability > 0.6 and sum(logprobs) / len(logprobs) < -1.0:
            return []
        if start_ms is not None and text_ids:
            text = self.tokenizer.decode(text_ids).strip()
            if text:
                segments.append(Segment(start_ms, None, text))
        return segments

    def transcribe(self, audio: wave.Wave_read, language: str | None = None) -> dict:
        language_token = (
            self.detect_language(audio) if language is None else self.language_token(language)
        )
        if language_token is None:
            return {"text": "", "language": None, "segments": []}
        language_code = self.tokenizer.id_to_token(language_token)[2:-2]
        segments = []
        total_frames = audio.getnframes()
        offset_samples = 0
        while offset_samples < total_frames:
            end_samples = min(offset_samples + WINDOW_SAMPLES, total_frames)
            window = read_window(audio, offset_samples, end_samples - offset_samples)
            final = end_samples == total_frames
            split_ms = None if final else quiet_split_ms(window)
            if split_ms is not None:
                window = window[:split_ms * SAMPLE_RATE // 1000]
            candidates = self.decode_window(window, language_token)
            committed, resume_ms = choose_segments(
                candidates, len(window) * 1000 // SAMPLE_RATE, final or split_ms is not None
            )
            offset_seconds = offset_samples / SAMPLE_RATE
            for segment in committed:
                assert segment.end_ms is not None
                start_ms, end_ms = trim_quiet_edges(window, segment.start_ms, segment.end_ms)
                segments.append({
                    "start": round(offset_seconds + start_ms / 1000, 3),
                    "end": round(offset_seconds + end_ms / 1000, 3),
                    "text": segment.text,
                })
            if final:
                break
            offset_samples += resume_ms * SAMPLE_RATE // 1000
        return {
            "text": " ".join(segment["text"] for segment in segments),
            "language": language_code,
            "segments": segments,
        }
