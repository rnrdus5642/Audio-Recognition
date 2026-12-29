import unittest
import numpy as np
from perturb import rate, output_size, resample


class TestPerturb(unittest.TestCase):
    def test_splits_ages_and_rotation(self):
        for key in ('0123ABCD', '00000000', 'FFFFFFFF', 'ABCDEF01'):
            for split in ('train', 'dev', 'test', 'monitor'):
                for age in (3, 4, 5, 6):
                    row = dict(audio_sha256=key, age=age, split=split)
                    for arm in ('natural', 'zero3', 'speed', 'speed10'):
                        seq = [rate(row, i, arm) for i in range(3)]
                        active = age == 3 and split == 'train' and arm.startswith('speed')
                        self.assertEqual(sorted(seq), [94, 100, 106] if active else [100] * 3)
                        self.assertEqual(seq[0], rate(row, 3, arm))

    def test_full_waveform_and_frequency(self):
        sr = 16000
        x = np.sin(np.arange(sr) * 2 * np.pi * 500 / sr).astype('f')
        copy = x.copy()
        self.assertIs(resample(x, 100), x)
        for s in (94, 106):
            y = resample(x, s)
            self.assertEqual(len(y), output_size(len(x), s))
            self.assertAlmostEqual(np.argmax(abs(np.fft.rfft(y))) * sr / len(y), 500*s/100, delta=1)
            self.assertLess(abs(float(np.mean(y*y)) - .5), .002)
            np.testing.assert_array_equal(y, resample(x, s))
            self.assertTrue(np.isfinite(y).all())
            self.assertGreater(abs(y[-20:]).max(), .9)
            self.assertGreater(abs(y[:20]).max(), .9)
            np.testing.assert_allclose(resample(np.ones(8000, 'f'), s)[30:-30], 1, atol=2e-6)
        np.testing.assert_array_equal(x, copy)


if __name__ == '__main__':
    unittest.main()
