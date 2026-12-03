import unittest

from h1_push_simulation import _load_checkpoint


class CheckpointLoadingTests(unittest.TestCase):
    def test_uses_weights_only_when_torch_supports_it(self):
        calls = []

        class Torch:
            @staticmethod
            def load(checkpoint, map_location=None, *, weights_only=None):
                calls.append((checkpoint, map_location, weights_only))
                return {"weight": "tensor"}

        result = _load_checkpoint(Torch, "checkpoint.pt")

        self.assertEqual(result, {"weight": "tensor"})
        self.assertEqual(calls, [("checkpoint.pt", "cpu", True)])

    def test_omits_weights_only_for_older_torch(self):
        calls = []

        class Torch:
            @staticmethod
            def load(checkpoint, map_location=None):
                calls.append((checkpoint, map_location))
                return {"weight": "tensor"}

        result = _load_checkpoint(Torch, "checkpoint.pt")

        self.assertEqual(result, {"weight": "tensor"})
        self.assertEqual(calls, [("checkpoint.pt", "cpu")])


if __name__ == "__main__":
    unittest.main()
