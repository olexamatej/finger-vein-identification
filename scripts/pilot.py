"""Run the bounded training-only overfit and validation pilot from YAML."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import load_config
from src.pilot import run_pilot


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",required=True,type=Path)
    parser.add_argument("--override",action="append",default=[],type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    report=run_pilot(load_config(args.config,overlays=args.override),args.output)
    print(json.dumps(report,indent=2))
    if not report["overfit_passed"]:
        raise SystemExit("Overfit criterion failed; do not launch the experiment matrix")


if __name__=="__main__":
    main()
