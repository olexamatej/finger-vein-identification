"""Manifest -> frozen validation -> checkpoint -> calibrated enrollment integration."""
from pathlib import Path
import subprocess
import tempfile
import unittest

import torch
from torch.nn import functional as F

from src.checkpoints import load_model
from src.config import PROJECT_ROOT, load_config
from src.data import make_training_loader
from src.evaluation import calibrate, embed_protocol, evaluate, make_validator, write_result
from src.inference import checkpoint_hash, enroll_protocol, match, predict
from src.models import build_model
from src.protocols import load_protocol, prepare_protocols
from src.training import train
from test_data import fixture


class FoundationIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_frozen_manifest_validation_calibration_and_gallery_binding(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            _, config=fixture(root)
            config["protocol"].update(output_dir=str(root/"protocols"),
                                     gallery_sessions={"fv_usm":"1"},probe_sessions={"fv_usm":"2"})
            paths=prepare_protocols(config,("val",))
            config,loader,_=make_training_loader(config)
            closed=load_protocol(paths["val-closed"],config)
            validate=make_validator(closed,config["protocol"]["target_fmr"])
            train(config,loader,root/"run",validate=validate,stop_after=1)
            model,_=train(config,loader,root/"run",validate=validate,resume=root/"run/latest.pt")
            checkpoint=root/"run/best.pt"
            model,saved=load_model(checkpoint)
            artifact=calibrate(embed_protocol(model,closed),checkpoint_hash(checkpoint),.01)
            write_result(root/"calibration.json",artifact)
            for kind in ("closed","open"):
                bundle=load_protocol(paths[f"val-{kind}"],config)
                result=evaluate(embed_protocol(model,bundle),artifact,checkpoint_hash(checkpoint))
                self.assertEqual(result["split"],"val")
                self.assertEqual(result["protocol_id"],bundle["protocol_id"])
                for db in result["databases"]:
                    self.assertEqual(result["databases"][db]["threshold"],artifact["databases"][db]["threshold"])
            gallery=enroll_protocol(checkpoint,paths["val-open"],root/"gallery.pt","fv_usm")
            self.assertEqual(gallery["database"],"fv_usm")
            self.assertEqual(len(gallery["people"]),len(gallery["identities"]))
            opened=load_protocol(paths["val-open"],config)
            row=opened["databases"]["fv_usm"]["probes"]["rows"][0]
            decisions=match(checkpoint,[root/row["path"]],root/"gallery.pt",database="fv_usm",
                            calibration_path=root/"calibration.json")
            self.assertEqual(len(decisions),1)
            predictions=predict(checkpoint,[root/row["path"]],root/"gallery.pt",root/"prediction",
                                database="fv_usm",calibration_path=root/"calibration.json",
                                explanation_dir=root/"custom-explanations")
            self.assertIn(predictions[0]["decision"],("accepted","unknown"))
            self.assertIn("nearest_person",predictions[0])
            self.assertIn("person",predictions[0])
            self.assertEqual(predictions[0]["embedding"],{"path":"embeddings.pt","row":0})
            self.assertEqual(predictions[0]["operating_point"]["source"], "validation_calibration")
            self.assertEqual(predictions[0]["operating_point"]["threshold"], artifact["databases"]["fv_usm"]["threshold"])
            self.assertTrue((root/"custom-explanations/0000.png").is_file())
            saved_embeddings=torch.load(root/"prediction/embeddings.pt",weights_only=True)
            self.assertEqual(saved_embeddings["embeddings"].shape[0],1)
            self.assertEqual(checkpoint_hash(checkpoint),saved_embeddings["checkpoint_sha256"])
            self.assertTrue((root/"prediction/predictions.json").is_file())
            with self.assertRaises(FileExistsError):
                predict(checkpoint,[root/row["path"]],root/"gallery.pt",root/"prediction",database="fv_usm")
            self.assertEqual(saved["config"]["validation"]["protocol_id"],closed["protocol_id"])
            changed_validator=make_validator(closed,.1)
            with self.assertRaisesRegex(ValueError,"validation protocol"):
                train(config,loader,root/"run",validate=changed_validator,resume=root/"run/latest.pt")

    def test_custom_scratch_control_gradients_both_resolutions(self):
        for size in (224,288):
            with self.subTest(size=size):
                config=load_config(PROJECT_ROOT/"configs/controls/convnext_matched.yaml",
                                   {"model":{"input_size":size,"embedding_dim":128,"num_classes":2}})
                model=build_model(config["model"])
                result=model(torch.randn(2,3,size,size))
                (F.cross_entropy(result["logits"],torch.tensor([0,1]))+result["u"].square().mean()).backward()
                for module in (model.backbone,model.projection,model.classifier):
                    gradients=[p.grad for p in module.parameters() if p.grad is not None]
                    self.assertTrue(gradients)
                    self.assertTrue(all(torch.isfinite(g).all() for g in gradients))

    def test_cli_refuses_test_phase_before_opening_input(self):
        result=subprocess.run([str(PROJECT_ROOT/".venv/bin/python"),str(PROJECT_ROOT/"scripts/evaluate.py"),
            "--mode","evaluate","--split","test","--checkpoint","missing.pt","--input","missing.json",
            "--calibration","missing-calibration.json","--output","unused.json"],capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn("--final-test",result.stderr)


if __name__=="__main__":
    unittest.main()
