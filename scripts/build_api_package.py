"""Build the deployable API package (step A.6).

Collects everything the API needs into one folder, ready for `cf push` to SAP BTP Cloud Foundry:
    build/api/
        api/main.py
        src/  (only the modules the service imports)
        models/  (models, metadata, demand history)
        requirements.txt  (versions pinned to this environment, so the saved models load correctly)
        runtime.txt, Procfile, manifest.yml

Run from the repository root:  python scripts/build_api_package.py
Test the package locally:      cd build/api  then  uvicorn api.main:app --port 8000
"""
import argparse
import shutil
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SRC_MODULES = ["__init__.py", "decision.py", "explain.py", "features.py", "service.py"]
MODEL_FILES = ["delay_model.pkl", "delay_model_meta.json",
               "demand_model.pkl", "demand_model_meta.json", "demand_history.csv"]
# packages imported at run time; pinned to the versions used for training (pickled models need the same versions)
PACKAGES = ["fastapi", "uvicorn", "pydantic", "pandas", "numpy", "scikit-learn", "lightgbm", "shap", "joblib"]

APP_NAME = "scm-prediction-api"



def build(out: Path):
    missing = [f for f in MODEL_FILES if not (ROOT / "models" / f).exists()]
    if missing:
        sys.exit(f"Missing model files: {missing}. Run notebooks 07 and 08 first.")

    if out.exists():
        shutil.rmtree(out)
    (out / "api").mkdir(parents=True)
    (out / "src").mkdir()
    (out / "models").mkdir()

    shutil.copy(ROOT / "api" / "main.py", out / "api" / "main.py")
    for m in SRC_MODULES:
        shutil.copy(ROOT / "src" / m, out / "src" / m)
    for f in MODEL_FILES:
        shutil.copy(ROOT / "models" / f, out / "models" / f)

    (out / "requirements.txt").write_text("\n".join(f"{p}=={version(p)}" for p in PACKAGES) + "\n")
    (out / "runtime.txt").write_text(f"python-{sys.version_info.major}.{sys.version_info.minor}.x\n")
    (out / "Procfile").write_text("web: uvicorn api.main:app --host 0.0.0.0 --port $PORT\n")
    (out / "manifest.yml").write_text(f"""applications:
- name: {APP_NAME}
  memory: 2048M
  disk_quota: 2048M
  buildpacks:
    - python_buildpack
  random-route: true
""")

    size_mb = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"Package built in {out} ({size_mb:.1f} MB)")
    print((out / "requirements.txt").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ROOT / "build" / "api"), help="output folder")
    build(Path(parser.parse_args().out))