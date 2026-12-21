import re
import unittest
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = CODE_ROOT / "scripts"
LAUNCH = SCRIPT_DIR / "train.sh"
SUBMIT = SCRIPT_DIR / "submit_job.py"
PRODUCTION = CODE_ROOT / "adavdr/necessity/production.py"
NECESSARY = CODE_ROOT / "adavdr/necessity/necessary.py"


class AdaVDREnvContractTest(unittest.TestCase):
    def test_runtime_envs_are_exported_and_forwarded(self):
        runtime = PRODUCTION.read_text() + NECESSARY.read_text()
        required = set(re.findall(r'os\.environ\.get\("(NECESSARY_[A-Z0-9_]+)"', runtime))
        launch = LAUNCH.read_text()
        submit = SUBMIT.read_text()
        self.assertTrue(required)
        for key in sorted(required):
            self.assertIn(f"export {key}=", launch, key)
            self.assertIn(key, submit.split(), key)

    def test_unused_necessity_knobs_are_absent(self):
        combined = LAUNCH.read_text() + SUBMIT.read_text()
        self.assertNotIn("NECESSITY_UNNECESSARY_WEIGHT", combined)
        self.assertNotIn("NECESSITY_PROBE_TIMEOUT", combined)


if __name__ == "__main__":
    unittest.main()
