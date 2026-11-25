import unittest
import numpy as np
from app.convert.infrastructure.humming_input import _moving_mean_same, normalize_quiet_humming

class QuietHummingTests(unittest.TestCase):
    def tone(self, amplitude, seconds=1):
        t=np.arange(round(22050*seconds))/22050
        return (amplitude*np.sin(2*np.pi*110*t)).astype(np.float32)
    def test_quiet_periodic_humming_gets_bounded_gain(self):
        original=self.tone(.001)
        out=normalize_quiet_humming(original,22050)
        self.assertGreater(np.max(abs(out)),np.max(abs(original))*2)
        self.assertLessEqual(np.max(abs(out)),np.max(abs(original))*16.001)
    def test_silence_noise_and_transients_are_not_boosted(self):
        rng=np.random.default_rng(22)
        for original in [np.zeros(22050,np.float32),rng.normal(0,.001,22050).astype(np.float32),self.tone(.001,.04)]:
            np.testing.assert_array_equal(original,normalize_quiet_humming(original,22050))
    def test_normal_volume_is_unchanged(self):
        original=self.tone(.1)
        np.testing.assert_array_equal(original,normalize_quiet_humming(original,22050))
    def test_loud_transient_is_never_clipped(self):
        original=self.tone(.001);original[100]=.8
        self.assertLessEqual(np.max(abs(normalize_quiet_humming(original,22050))),.951)
    def test_dynamic_drop_periodic_humming_is_leveled_while_noise_is_unchanged(self):
        sr=16000
        t=np.arange(sr*3,dtype=np.float32)/sr
        env=np.where(t<0.45,0.6,0.06).astype(np.float32)
        humming=(env*np.sin(2*np.pi*165.0*t)).astype(np.float32)
        leveled=normalize_quiet_humming(humming,sr)
        tail_rms_before=float(np.sqrt(np.mean(humming[sr:]**2)))
        tail_rms_after=float(np.sqrt(np.mean(leveled[sr:]**2)))
        self.assertGreater(tail_rms_after,tail_rms_before*2.0)
        self.assertLessEqual(float(np.max(np.abs(leveled))),0.851)
        rng=np.random.default_rng(7)
        noise=(env*rng.normal(0.0,0.4,size=sr*3)).astype(np.float32)
        np.testing.assert_array_equal(noise,normalize_quiet_humming(noise,sr))

    def test_moving_mean_same_matches_numpy_convolve_across_window_parities(self):
        rng = np.random.default_rng(99)
        for length in (17, 250, 4096):
            arr = rng.normal(size=length).astype(np.float64)
            for win in (5, 6, 7, 120, 640):
                ref = np.convolve(arr, np.ones(win, dtype=np.float64) / win, mode="same")
                got = _moving_mean_same(arr, win)
                np.testing.assert_allclose(got, ref, atol=1e-11, rtol=1e-11)
