import unittest

from app.convert.infrastructure.inference_capacity import Usage, plan_capacity, size_slots
from app.load_env import load_env


class FakeCard:
    """VRAM and memory in use: a base plus a fixed cost per started worker."""

    def __init__(self, base=Usage(300, 1500), worker=Usage(150, 400)):
        self.base, self.worker, self.workers = base, worker, 0

    def usage(self):
        return Usage(self.base.vram_mib + self.workers * self.worker.vram_mib,
                     self.base.memory_mib + self.workers * self.worker.memory_mib)

    def start(self):
        self.workers += 1


class SizeSlotsTest(unittest.TestCase):
    def test_starts_workers_for_the_largest_candidate_that_fits_vram(self):
        card = FakeCard()
        # 300 + 3 × (150 + 200) = 1350 ≤ 1400 VRAM; 4 slots would need 1700.
        chosen, worker = size_slots((1, 2, 3, 4), usage=card.usage, start_worker=card.start,
                                    request=Usage(200, 50), budget=Usage(1400, 10_000))
        self.assertEqual((3, 3), (chosen, card.workers))
        self.assertEqual(Usage(150, 400), worker)

    def test_container_memory_can_be_the_tighter_limit(self):
        card = FakeCard()
        # VRAM would allow 4; memory 1500 + 2 × (400 + 50) = 2400 ≤ 2500, 3 slots need 2850.
        chosen, _ = size_slots((1, 2, 3, 4), usage=card.usage, start_worker=card.start,
                               request=Usage(10, 50), budget=Usage(10_000, 2_500))
        self.assertEqual((2, 2), (chosen, card.workers))

    def test_without_basic_pitch_only_requests_count(self):
        card = FakeCard()
        chosen, _ = size_slots((1, 2, 4), usage=card.usage, start_worker=None,
                               request=Usage(300, 0), budget=Usage(1_000, 10_000))
        self.assertEqual((2, 0), (chosen, card.workers))

    def test_a_card_too_small_for_one_slot_fails_startup(self):
        card = FakeCard()
        with self.assertRaisesRegex(RuntimeError, "No concurrency candidate fits"):
            size_slots((1, 2), usage=card.usage, start_worker=card.start,
                       request=Usage(900, 0), budget=Usage(1_000, 10_000))

    def test_candidates_are_sorted_unique_positive_integers(self):
        settings = load_env({"HTI_CONCURRENCY_CANDIDATES": "4, 1,2,2"})
        self.assertEqual((1, 2, 4), settings.concurrency_candidates)
        for text in ("", "0,1", "two"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                load_env({"HTI_CONCURRENCY_CANDIDATES": text})

    def test_without_cuda_the_smallest_candidate_runs(self):
        class Pool:
            started = 0

            def start(self, count):
                self.started += count

        pool = Pool()
        plan = plan_capacity(transcriber=None, basic_pitch=pool, device="cpu", sample_rate=22_050,
                             candidates=(2, 3), vram_budget_fraction=0.85, memory_budget_fraction=0.85)
        self.assertEqual((2, 2), (plan.concurrency, pool.started))


if __name__ == "__main__":
    unittest.main()
