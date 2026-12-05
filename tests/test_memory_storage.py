from pathlib import Path
import tempfile
import unittest

import torch

from daih.memory_storage import append_memory_item, iter_memory_items, shard_directory


class MemoryStorageTests(unittest.TestCase):
    def test_file_size_file_count_and_capacity_are_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "observation_memory.pt"
            for index in range(30):
                append_memory_item(
                    path, "observations", {"index": index, "payload": "x" * 1500},
                    capacity=12, max_file_size_bytes=4096, max_files=8,
                )
            shards = list(shard_directory(path).glob("*.pt"))
            records = list(iter_memory_items(path, "observations"))
            self.assertLessEqual(len(shards), 8)
            self.assertTrue(all(shard.stat().st_size <= 4096 for shard in shards))
            self.assertLessEqual(len(records), 12)
            self.assertEqual(records[-1]["index"], 29)

    def test_legacy_memory_migrates_and_metadata_survives(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "observation_memory.pt"
            torch.save({
                "version": 3,
                "observations": [{"index": 1}, {"index": 2}],
                "online_free_energy_stats": {"sum": 5.0, "count": 1},
            }, path)
            append_memory_item(
                path, "observations", {"index": 3}, capacity=10,
                max_file_size_bytes=4096, max_files=4,
            )
            payload = torch.load(path, map_location="cpu", weights_only=False)
            records = list(iter_memory_items(path, "observations"))
            self.assertNotIn("observations", payload)
            self.assertEqual(payload["online_free_energy_stats"]["sum"], 5.0)
            self.assertEqual([item["index"] for item in records], [1, 2, 3])

    def test_oversized_single_record_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "transition_memory.pt"
            with self.assertRaises(ValueError):
                append_memory_item(
                    path, "transitions", {"payload": "x" * 10000},
                    capacity=10, max_file_size_bytes=4096, max_files=4,
                )


if __name__ == "__main__":
    unittest.main()
