"""Supported YAML settings fail early and future plans are not runnable presets."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from src.config import PROJECT_ROOT, load_config
from src.data import person_subsets

MODEL = PROJECT_ROOT / "configs/experiments/deit_tiny.yaml"


class ConfigContractTests(unittest.TestCase):
    def test_unknown_keys_and_unsupported_activation_fail_before_resolution(self):
        invalid = [({"training":{"head_lrr":.1}},"training.head_lrr"),
                   ({"runtime":{"extration_batch_size":2}},"runtime.extration_batch_size"),
                   ({"preprocessing":{"augmentation":{"rotaton_degrees":2}}},"rotaton_degrees"),
                   ({"occlusion":{"enabled":True}},"occlusion.enabled"),
                   ({"occlusion":{"enabled":0}},"occlusion.enabled"),
                   ({"occlusion":{"enabled":False,"fractions":[.25]}},"occlusion.enabled"),
                   ({"selector":{"mode":"guided"},"model":{"timm_name":"convnext_femto.fb_in1k"}},"supports only the DeiT"),
                   ({"selector":{"mode":"unknown"}},"selector.mode"),
                   ({"training":{"seeds":[42]}},"training.seeds"),
                   ({"training":{"optimizer":"sgd"}},"training supports"),
                   ({"protocol":{"target_fmr":float("nan")}},"protocol.target_fmr"),
                   ({"protocol":{"enrolled_person_fraction":None}},"protocol.enrolled_person_fraction")]
        for override, message in invalid:
            with self.subTest(override=override), patch("src.config.resolve_preprocessing") as resolver:
                with self.assertRaisesRegex(ValueError,message):
                    load_config(MODEL,override)
                resolver.assert_not_called()

    def test_old_resolved_config_loads_without_the_disabled_occlusion_placeholder(self):
        expected = load_config(MODEL)
        with tempfile.TemporaryDirectory() as directory:
            legacy = Path(directory) / "resolved-config.yaml"
            legacy.write_text(yaml.safe_dump({**expected, "occlusion": {"enabled": False}}))
            actual = load_config(legacy)
        self.assertNotIn("occlusion", actual)
        self.assertEqual(actual, expected)

    def test_native_model_kwargs_are_not_a_project_allowlist(self):
        config=load_config(MODEL,{"model":{"kwargs":{"qk_norm":True}}})
        self.assertTrue(config["model"]["kwargs"]["qk_norm"])
        self.assertEqual(config["runtime"]["extraction_batch_size"],64)

    def test_custom_subset_grid_includes_only_grid_and_active_fraction(self):
        config=load_config(MODEL,{"data":{"subset_fractions":[.2,.6],"subset_fraction":.4}})
        rows=[{"split":"train","database":"fv_usm","group":f"p{i}"} for i in range(10)]
        result=person_subsets(rows,config["data"])
        self.assertEqual(set(result),{"0.2","0.4","0.6"})
        self.assertEqual([len(result[k]["fv_usm"]) for k in ("0.2","0.4","0.6")],[2,4,6])
        self.assertTrue(set(result["0.2"]["fv_usm"]) < set(result["0.4"]["fv_usm"]) < set(result["0.6"]["fv_usm"]))

    def test_supported_presets_resolve_and_planning_notes_are_rejected(self):
        for folder in ("data","tracking","preprocessing","training","pilots","ablations","runtime"):
            for path in (PROJECT_ROOT/"configs"/folder).glob("*.yaml"):
                with self.subTest(path=path):
                    load_config(MODEL,overlays=[path])
        with self.assertRaisesRegex(ValueError,"training_seeds"):
            load_config(MODEL,overlays=[PROJECT_ROOT/"configs/future/experiments.yaml"])


if __name__=="__main__":
    unittest.main()
