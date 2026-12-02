from io import BytesIO
import unittest
import wave

import numpy as np

from transcription.whisper import (
    SAMPLE_RATE,
    Segment,
    TranscriptionInputError,
    choose_segments,
    open_wav,
    quiet_split_ms,
    read_window,
    trim_quiet_edges,
)


class WavTest(unittest.TestCase):
    def make_wav(self):
        stream = BytesIO()
        with wave.open(stream, "wb") as audio:
            audio.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            audio.writeframes(np.array([0, 16384, -16384, 8192], dtype="<i2").tobytes())
        stream.seek(0)
        return stream

    def test_reads_at_sample_offsets_from_a_seekable_file(self):
        with open_wav(self.make_wav()) as audio:
            np.testing.assert_array_equal(read_window(audio, 1, 2), [0.5, -0.5])
            np.testing.assert_array_equal(read_window(audio, 0, 1), [0])

    def test_rejects_truncated_data(self):
        truncated = BytesIO(self.make_wav().getvalue()[:-1])
        with self.assertRaisesRegex(TranscriptionInputError, "truncated"):
            with open_wav(truncated):
                self.fail("The truncated WAV was accepted")

    def test_rejects_data_chunk_extending_beyond_riff(self):
        raw = bytearray(self.make_wav().getvalue())
        raw[4:8] = (36).to_bytes(4, "little")
        with self.assertRaisesRegex(TranscriptionInputError, "readable WAV"):
            with open_wav(BytesIO(raw)):
                self.fail("The malformed RIFF was accepted")


class SegmentTimingTest(unittest.TestCase):
    def test_rewinds_to_start_of_segment_at_window_edge(self):
        first = Segment(1020, 4240, "First phrase.")
        crossing = Segment(27600, 30000, "Speech crossing the boundary.")
        self.assertEqual(
            choose_segments([first, crossing], 30000, final=False),
            ([first], 27600),
        )

    def test_advances_when_the_first_utterance_fills_the_window(self):
        unfinished = Segment(0, None, "Long utterance.")
        self.assertEqual(
            choose_segments([unfinished], 30000, final=False),
            ([Segment(0, 30000, unfinished.text)], 30000),
        )

    def test_quiet_split_keeps_the_start_of_boundary_speech(self):
        window = np.zeros(30 * SAMPLE_RATE, dtype=np.float32)
        window[28 * SAMPLE_RATE:] = 0.1
        self.assertEqual(quiet_split_ms(window), 27840)

    def test_trims_silent_edges_from_model_bounds(self):
        window = np.zeros(4 * SAMPLE_RATE, dtype=np.float32)
        window[SAMPLE_RATE:3 * SAMPLE_RATE] = 0.1
        self.assertEqual(trim_quiet_edges(window, 0, 4000), (1000, 3000))


if __name__ == "__main__":
    unittest.main()
