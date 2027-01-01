"""Compare releases, check model integrity and stage historical prediction bundles."""
import argparse
from pathlib import Path
import json
import hashlib
import subprocess
import re

FILES = ["lib/model.json","lib/experiments.json","lib/frontier.json","lib/explain.json","lib/reliability.json","tests/parity.json"]


def validate(root=Path(".")):
    model,experiments,frontier,explain,audit,parity=[json.loads((root/p).read_bytes()) for p in FILES]
    digest = hashlib.sha256(Path("data/telco_churn.csv").read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    if model["digest"] != digest:
        raise ValueError("Training sample differs from the fitted release")
    incumbent=model["report"]["Logistic regression"]["test"]
    candidate=min(audit["models"],key=lambda m:m["validation"])
    if incumbent["auc"] < .80 or incumbent["brier"] > .16 or len(parity)<20:
        raise ValueError("Baseline or parity checks failed")
    if abs(audit["models"][0]["auc"]-incumbent["auc"])>1e-5 or frontier["n"]!=sum(model["counts"]):
        raise ValueError("Audit and predictor use different samples")
    if len(explain["audit"])<7 or experiments["test"]!=model["counts"][2]:
        raise ValueError("Missing release diagnostics")
    return dict(incumbent="Logistic",challenger=candidate["name"],candidateValidation=candidate["validation"],
                validationGain=audit["models"][0]["validation"]-candidate["validation"],
                mode="review only",artifacts={p:hashlib.sha256((root/p).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in FILES})


def stage(revision):
    if not re.fullmatch("[a-f0-9]{7,40}",revision):
        raise ValueError("Specify a commit hash")
    subprocess.run(["git","merge-base","--is-ancestor",revision,"HEAD"],check=True)
    folder=Path(".tmp/rollback")/revision
    for p in FILES:
        file=folder/p
        file.parent.mkdir(parents=True,exist_ok=True)
        file.write_bytes(subprocess.check_output(["git","show",revision+":"+p]))
    return validate(folder)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stage")
    mode.add_argument("--verify",action="store_true")
    mode.add_argument("--write",action="store_true")
    args=parser.parse_args()
    result = stage(args.stage) if args.stage else validate()
    manifest = Path("lib/registry.json")
    if args.verify and result != json.loads(manifest.read_bytes()):
        raise ValueError("Model release fingerprints changed. Review the artifacts before updating the registry.")
    if args.write:
        manifest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result,indent=2))
