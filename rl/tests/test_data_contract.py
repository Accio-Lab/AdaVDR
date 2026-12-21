import unittest

from adavdr.data.prepare_necessity_data import attach
from adavdr.data.validate_data import validate_necessary_probe


def probe():
    segment = {"entity_index": 0, "steps": [1, 2], "source_tool": "image_search"}
    return {
        "schema_version": 2,
        "knowledge_query": "query",
        "expected_answer": "answer",
        "visual_probes": [{
            "entity_index": 0, "canonical": "entity", "aliases": [],
            "visual_description": "visible entity", "reference_segment": segment,
        }],
        "reference_segments": [segment],
    }


class AdaVDRDataContractTest(unittest.TestCase):
    def test_attach_copies_existing_probe_without_synthesis(self):
        canonical = [{"sample_id": "a", "necessary_probe": probe()}]
        result = attach([{"sample_id": "a", "question": "q"}], canonical)
        self.assertEqual(result[0]["necessary_probe"], canonical[0]["necessary_probe"])

    def test_attach_rejects_missing_probe(self):
        with self.assertRaisesRegex(RuntimeError, "no canonical"):
            attach([{"sample_id": "missing"}], [{"sample_id": "a", "necessary_probe": probe()}])

    def test_schema_rejects_duplicate_entity_indices(self):
        value = probe()
        value["visual_probes"].append(dict(value["visual_probes"][0]))
        row = {"sample_id": "a", "video_path": __file__, "necessary_probe": value}
        self.assertIn("invalid or duplicate entity_index", validate_necessary_probe(row))

    def test_schema_accepts_version_two(self):
        row = {"sample_id": "a", "video_path": __file__, "necessary_probe": probe()}
        self.assertEqual(validate_necessary_probe(row), [])


if __name__ == "__main__":
    unittest.main()
