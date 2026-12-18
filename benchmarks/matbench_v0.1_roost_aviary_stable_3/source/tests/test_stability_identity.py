"""Independent policy/source/protocol verification; no datasets or GPU."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import test_verifier as fixture

audit, runner = fixture.audit, fixture.runner
ROOT = Path(__file__).resolve().parents[1]


class StabilityIdentityTests(unittest.TestCase):
    def protocol(self):
        identity = runner.training_stability_identity()
        return {"protocol_version": 5, "training_stability": identity,
                "training_stability_sha256": audit.sha(identity)}

    def test_independently_declared_policy_matches_and_rejects_changed_bounds(self):
        protocol = self.protocol()
        self.assertEqual(audit.check_training_stability(protocol, protocol), runner.training_stability_identity())
        for section, field, value in (("robust_l1", "sigma_floor_normalized", 1e-2),
                                      ("gradient_clipping", "max_norm", 5.0),
                                      ("gradient_clipping", "norm_dtype", "float32")):
            changed = copy.deepcopy(protocol)
            changed["training_stability"][section][field] = value
            changed["training_stability_sha256"] = audit.sha(changed["training_stability"])
            with self.subTest(field=field), self.assertRaisesRegex(AssertionError, "identity differs"):
                audit.check_training_stability(changed)

    def test_changed_source_plan_hash_or_legacy_protocol_rejected(self):
        protocol = self.protocol()
        for version in (2, 3, 4):
            with self.subTest(version=version), self.assertRaisesRegex(AssertionError, "version 5"):
                audit.check_training_stability({**protocol, "protocol_version": version})
        changed = copy.deepcopy(protocol)
        changed["training_stability_sha256"] = "0" * 64
        with self.assertRaisesRegex(AssertionError, "hash differs"):
            audit.check_training_stability(protocol, changed)
        with self.assertRaisesRegex(AssertionError, "identity differs"):
            audit.check_training_stability(protocol, {})
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as temporary:
            source = Path(temporary) / "training_stability.py"
            source.write_bytes(audit.STABILITY_FILE.read_bytes() + b"\n# tampered test copy\n")
            with patch.object(audit, "STABILITY_FILE", source):
                with self.assertRaisesRegex(AssertionError, "identity differs"):
                    audit.check_training_stability(protocol)

    def test_checkpoint_parameters_and_optimizer_nonfinite_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as temporary:
            path = Path(temporary) / "test.pt"
            for field in ("state_dict", "optimizer"):
                state = {"state_dict": {"weight": torch.ones(1)}, "optimizer": {"exp_avg_sq": torch.ones(1)}}
                state[field]["bad"] = torch.tensor(float("inf"))
                torch.save(state, path)
                with self.subTest(field=field), self.assertRaisesRegex(AssertionError, "Non-finite checkpoint"):
                    audit.load_checkpoint(path)

    def test_clipping_evidence_and_failure_reason_are_checked(self):
        audit.check_stability_history([{"training_metrics": {"Loss": -2.0, "LargestGradientNormBeforeClip": 1e20}}])
        with self.assertRaisesRegex(AssertionError, "lacks"):
            audit.check_stability_history([{"training_metrics": {"Loss": 0.0}}])
        with self.assertRaisesRegex(AssertionError, "Invalid"):
            audit.check_stability_history([{"training_metrics": {"Loss": 0.0, "LargestGradientNormBeforeClip": -1}}])
        self.assertTrue(audit.declared_numerical_failure("Non-finite raw_gradients: weight"))
        self.assertFalse(audit.declared_numerical_failure("Non-finite arbitrary excuse: skip"))


if __name__ == "__main__":
    unittest.main()
