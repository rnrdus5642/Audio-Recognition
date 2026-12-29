"""Protect audio alignment, original recordings, and empty/short input semantics."""
import unittest
import numpy as np
from common import transform


class AudioAlignment(unittest.TestCase):
    def test_identical_kept_samples_but_different_time_coordinates(self):
        # Two labelled words, with known samples outside them. Padding is already in the intervals.
        wave = np.arange(1600, dtype=np.float32)
        untouched = wave.copy()
        spans = [{'start': 100, 'end': 600}, {'start': 1000, 'end': 1500}]
        muted = transform(wave, spans, 'mute')
        joined = transform(wave, spans, 'concat')
        self.assertEqual(len(muted), 1600)
        self.assertEqual(len(joined), 1000)
        np.testing.assert_array_equal(muted[1000:1500], wave[1000:1500])
        np.testing.assert_array_equal(joined[500:], wave[1000:1500])
        np.testing.assert_array_equal(muted[600:1000], 0)
        np.testing.assert_array_equal(wave, untouched)

    def test_no_speech_skips_both_variants(self):
        wave = np.ones(40000, dtype=np.float32)
        self.assertIsNone(transform(wave, [], 'mute'))
        self.assertIsNone(transform(wave, [], 'concat'))
        np.testing.assert_array_equal(transform(wave, [], 'original'), wave)

    def test_short_convolution_input_is_only_minimally_padded(self):
        wave = np.ones(40000, dtype=np.float32)
        joined = transform(wave, [{'start': 160, 'end': 320}], 'concat')
        self.assertEqual(len(joined), 400)
        np.testing.assert_array_equal(joined[:160], 1)
        np.testing.assert_array_equal(joined[160:], 0)

    def test_overlapping_or_out_of_bounds_spans_are_rejected(self):
        for spans in ([{'start': -1, 'end': 500}], [{'start': 0, 'end': 50000}],
                      [{'start': 0, 'end': 500}, {'start': 499, 'end': 800}]):
            with self.assertRaises(AssertionError):
                transform(np.zeros(40000), spans, 'concat')


if __name__ == '__main__':
    unittest.main()
