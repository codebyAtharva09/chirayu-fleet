"""One command from NASA's download to a monitored fleet: pipeline (training, evaluation, agent, drills,
MLflow tracking and registry, retraining flow) -> edge pack -> tests of everything produced -> dashboard.

    python run_all.py --data CMAPSSData.zip              # NASA's download as is: tests + full pipeline
    python run_all.py --data ../data/CMAPSS --serve      # ... then start the API, the dashboard and the MLflow UI
"""
import argparse
import io
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NEEDED = [f"{kind}_FD00{i}.txt" for i in range(1, 5) for kind in ("train", "test", "RUL")]


def unpack(archive):
    """Extract the 12 C-MAPSS files from NASA's zip (flat, inside a folder, or inside a nested zip) into a folder
    next to it. Only those names are written, flat, so the archive's own paths are never trusted."""
    target = archive.with_suffix("")
    if all((target / f).exists() for f in NEEDED):
        return target
    target.mkdir(exist_ok=True)

    def scan(zf):
        found = 0
        for info in zf.infolist():
            base = Path(info.filename).name
            if base in NEEDED:
                (target / base).write_bytes(zf.read(info))
                found += 1
            elif base.lower().endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(zf.read(info))) as inner:
                    found += scan(inner)
        return found

    with zipfile.ZipFile(archive) as zf:
        scan(zf)
    print(f"extracted C-MAPSS files to {target}")
    return target


def environment_check():
    """Name every installed package whose version differs from requirements.txt, so a changed dependency is noticed
    before it changes a number (the reference results used PyTorch 2.6; see the README's reproduction tolerance)."""
    from importlib.metadata import PackageNotFoundError, version
    diffs = []
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if "==" not in line:
            continue
        name, want = line.split("==")
        try:
            have = version(name)
        except PackageNotFoundError:
            have = "missing"
        if have.split("+")[0] != want:
            diffs.append(f"{name} {have} (requirements.txt pins {want})")
    print("environment matches requirements.txt" if not diffs else
          "WARNING: package versions differ from requirements.txt: " + "; ".join(diffs), flush=True)
    return diffs


def run(step, cmd):
    print(f"\n=== {step}: {' '.join(cmd)}", flush=True)
    if subprocess.run(cmd, cwd=ROOT, env={**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1"}).returncode:
        sys.exit(f"{step} failed - stopping.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="NASA's CMAPSSData.zip, or a folder with its text files")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--analysis", action="store_true", help="also run the ablations, bootstrap intervals and validation checks (~40 min on a laptop GPU)")
    ap.add_argument("--fleet-demo", action="store_true",
                    help="also onboard the simulated compressor fleet from its mapping file and run it (~4 min)")
    ap.add_argument("--serve", action="store_true", help="start the maintenance API, the dashboard and the MLflow UI afterwards")
    args = ap.parse_args()
    if sys.version_info < (3, 11):
        sys.exit(f"Python 3.11 or newer is needed (pandas 3); this is {sys.version.split()[0]}.")

    data = Path(args.data).resolve()
    if data.suffix.lower() == ".zip":
        data = unpack(data)
    missing = [f for f in NEEDED if not (data / f).exists()]
    if missing:
        sys.exit(f"{data} is missing {', '.join(missing)}")
    environment_check()
    os.environ["TELIPORT_DATA"] = str(data)  # every later step and the tests read NASA's files from here
    run("pipeline", [sys.executable, "run_experiments.py", "--data", str(data)])
    if args.analysis:
        run("analysis", [sys.executable, "analysis.py", "--data", str(data)])
        run("validation checks", [sys.executable, "fold_check.py", "--data", str(data)])
        run("nested threshold check", [sys.executable, "fold_check.py", "--data", str(data), "--nested-only"])
        run("slow sensor faults", [sys.executable, "sensor_faults.py", "--data", str(data)])
        run("warning detectors compared", [sys.executable, "anomaly_compare.py", "--data", str(data)])
    # the retraining loop on the served fleet-FD001 bundle, through the API, in a scratch registry
    run("served-model retraining", [sys.executable, "served_retrain.py", "--data", str(data)])
    for fleet in ("FD001", "FD002", "FD003", "FD004"):  # each pack is checked against the deployed model
        run(f"edge pack {fleet}", [sys.executable, "edge/export.py", "--fleet", fleet, "--data", str(data)])
    run("model card", [sys.executable, "model_card.py"])
    run("verify headline numbers", [sys.executable, "verify_results.py", "--data", str(data)])
    if args.fleet_demo:  # a second machine type, onboarded with one mapping file and no code changes
        sim, comp = ROOT / "fleets" / "compressor_data", ROOT / "data" / "fleets" / "COMP"
        run("simulate compressor fleet", [sys.executable, "fleets/compressor_sim.py", "--out", str(sim)])
        run("onboard it", [sys.executable, "onboard.py", "--mapping", "fleets/compressor.json",
                           "--train", str(sim / "compressors_train.csv"), "--test", str(sim / "compressors_test.csv"),
                           "--rul", str(sim / "compressors_rul.csv"), "--out", str(comp)])
        run("pipeline on it", [sys.executable, "run_experiments.py", "--data", str(comp), "--subsets", "COMP",
                               "--out", "artifacts/fleets/COMP"])
        run("fault modes vs truth", [sys.executable, "fleets/check_fault_modes.py"])
        run("its model card", [sys.executable, "model_card.py", "--artifacts", "artifacts/fleets/COMP", "--note",
                               "Simulated industrial compressor fleet, onboarded with fleets/compressor.json"])
    if not args.skip_tests:  # last, so they also check what this run produced (registry, serving, edge pack)
        run("tests", [sys.executable, "-m", "pytest", "-q"])
    if args.serve:
        subprocess.Popen([sys.executable, "-m", "mlflow", "ui", "--backend-store-uri",
                          f"sqlite:///{(ROOT / 'mlops' / 'mlflow.db').as_posix()}", "--port", "5000"], cwd=ROOT)
        print("\nMLflow UI: http://127.0.0.1:5000")
        subprocess.Popen([sys.executable, "-m", "uvicorn", "api:app", "--port", "8000"], cwd=ROOT)
        print("maintenance API: http://127.0.0.1:8000/docs  (stream engines into it: python fleet_sim.py --engines 5)")
        run("dashboard", [sys.executable, "-m", "streamlit", "run", "dashboard.py"])


if __name__ == "__main__":
    main()
