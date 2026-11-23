from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from benchmarks.lane.learning import replay_tiny_unet as pilot


class Video:
    def __init__(self, frames):
        self.frames = iter(frames)

    def read(self):
        frame = next(self.frames, None)
        return frame is not None, frame

    def grab(self):
        return next(self.frames, None) is not None


class ReplayTests(TestCase):
    def test_lag_skips_old_frames_and_breaks_missing_streak(self):
        clock = 0.0

        def sleep(seconds):
            nonlocal clock
            clock += seconds

        observed = []

        def predict(frame):
            nonlocal clock
            observed.append(int(frame[0, 0, 0]))
            clock += 0.21 if len(observed) == 1 else 0.01
            return SimpleNamespace(found=False, status="missing_boundary")

        video = Video(np.full((10, 20, 3), i, dtype=np.uint8) for i in range(4))
        with patch.object(pilot, "perf_counter", lambda: clock), patch.object(pilot, "sleep", sleep):
            result = pilot.replay(video, 10, predict, False)
        self.assertEqual(observed, [0, 2, 3])
        self.assertEqual(result["skipped_frames"], 1)
        self.assertEqual(result["processed_frames"], 3)
        self.assertEqual(result["statuses"], {"missing_boundary": 3})
        self.assertAlmostEqual(result["longest_observed_no_pair_s"], 0.2)
        self.assertGreater(result["scheduled_to_result_ms_p95"], 100)

    def test_preview_shows_only_the_current_result_and_can_stop(self):
        line = SimpleNamespace(x1=100, y1=200, x2=120, y2=160)
        predictions = iter([SimpleNamespace(found=True, status="detected", left=line, right=line),
                            SimpleNamespace(found=False, status="missing_boundary")])
        video = Video([np.zeros((224, 640, 3), dtype=np.uint8)] * 3)
        with patch.object(pilot, "perf_counter", return_value=1.0) as clock, \
             patch.object(pilot, "sleep"), patch.object(pilot.cv2, "imshow") as show, \
             patch.object(pilot.cv2, "waitKey", side_effect=[-1, ord("q")]):
            clock.side_effect = [1.0, 1.0, 1.02, 1.02, 1.02, 1.12, 1.12]
            result = pilot.replay(video, 10, lambda frame: next(predictions), True)
        self.assertTrue(result["stopped_by_user"])
        self.assertEqual(result["processed_frames"], 2)
        self.assertEqual(show.call_args_list[0].args[1][200, 100].tolist(), [0, 255, 0])
        self.assertEqual(show.call_args_list[1].args[1][200, 100].tolist(), [0, 0, 0])
