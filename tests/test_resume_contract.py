"""Production resume cannot replace manifest or validator contracts with metadata."""
import copy
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch

from src.config import PROJECT_ROOT, load_config
from src.data import make_training_loader
from src.evaluation import make_validator
from src.protocols import load_protocol, prepare_protocols
from src.training import train
from test_data import fixture, write_manifest


class ResumeContractTests(unittest.TestCase):
    def test_unprovenanced_tensor_input_is_not_production(self):
        config=load_config(PROJECT_ROOT/"configs/experiments/deit_tiny.yaml",{"model":{"num_classes":2}})
        with tempfile.TemporaryDirectory() as tmp, patch("src.training.build_model") as factory:
            with self.assertRaisesRegex(ValueError,"manifest loader with data provenance"):
                train(config,[(torch.zeros(4,3,224,224),torch.tensor([0,0,1,1]))],tmp)
            factory.assert_not_called()

    def test_resolved_resume_requires_validator_and_rejects_changed_data_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows,config=fixture(root)
            config["protocol"].update(output_dir=str(root/"protocols"),gallery_sessions={"fv_usm":"1"},probe_sessions={"fv_usm":"2"})
            paths=prepare_protocols(config,("val",))
            config,loader,_=make_training_loader(config)
            validate=make_validator(load_protocol(paths["val-closed"],config),config["protocol"]["target_fmr"])
            train(config,loader,root/"run",validate=validate,stop_after=1)
            checkpoint=root/"run/latest.pt"
            resolved=load_config(root/"run/resolved-config.yaml")
            with self.assertRaisesRegex(ValueError,"actual matching validator"):
                train(resolved,loader,root/"run",resume=checkpoint)
            without_metadata=copy.deepcopy(resolved)
            without_metadata.pop("validation")
            with self.assertRaisesRegex(ValueError,"actual matching validator"):
                train(without_metadata,loader,root/"run",resume=checkpoint)
            keys=list(loader.dataset.class_mapping)
            loader.dataset.class_mapping[keys[0]],loader.dataset.class_mapping[keys[1]]=loader.dataset.class_mapping[keys[1]],loader.dataset.class_mapping[keys[0]]
            with self.assertRaisesRegex(ValueError,"mapping"):
                train(resolved,loader,root/"run",resume=checkpoint,validate=validate)
            rows[0]["sha256"]="0"*64
            write_manifest(root,rows)
            changed,changed_loader,_=make_training_loader(config)
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                train(changed,changed_loader,root/"run",resume=checkpoint,validate=validate)

    def test_resume_applies_runtime_extraction_batch_override(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, config = fixture(root)
            config["parameter_gate"]["enabled"] = False
            config, loader, _ = make_training_loader(config)
            train(config, loader, root/"run", stop_after=1)
            resumed = load_config(root/"run/resolved-config.yaml")
            resumed["runtime"]["extraction_batch_size"] = 1
            model, history = train(resumed, loader, root/"run", resume=root/"run/latest.pt")
            self.assertEqual(model.extraction_batch_size, 1)
            self.assertEqual(len(history), 2)
            saved = torch.load(root/"run/latest.pt", weights_only=True)
            self.assertEqual(saved["config"]["runtime"]["extraction_batch_size"], 1)

    def test_production_cli_has_no_batches_escape_hatch(self):
        result=subprocess.run([str(PROJECT_ROOT/".venv/bin/python"),str(PROJECT_ROOT/"scripts/train.py"),
            "--config",str(PROJECT_ROOT/"configs/experiments/deit_tiny.yaml"),"--output","unused", "--batches","fake.pt"],
            text=True,capture_output=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn("unrecognized arguments",result.stderr)


if __name__=="__main__":
    unittest.main()
