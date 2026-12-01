"""End-to-end smoke test: every script on synthetic roads in a temp folder.

No internet needed (YOLO trains from scratch for 1 epoch), so it checks the
plumbing, not accuracy. Takes about 2 to 4 minutes on CPU.   python tests/e2e_smoke.py
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def run(cmd, env):
    print(f"\n$ python {' '.join(cmd)}", flush=True)
    r = subprocess.run([sys.executable] + cmd, cwd=REPO, env=env, text=True, capture_output=True,
                       encoding="utf-8", errors="replace", timeout=1800)
    tail = [l for l in r.stdout.splitlines() if l.strip()][-8:]
    print("\n".join(tail))
    if r.returncode:
        print(r.stderr[-3000:])
        raise SystemExit(f"FAILED: {cmd}")
    return r.stdout


def main():
    root = Path(tempfile.mkdtemp(prefix="rs_e2e_"))
    env = {**os.environ, "RS_ROOT": str(root), "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    run(["scripts/make_synthetic.py", "--per-country", "40"], env)
    run(["scripts/prepare_rdd.py", "--src", str(root / "data" / "synthetic_rdd"),
         "--train-countries", "Japan", "--test-countries", "United_States"], env)
    run(["scripts/train_classic.py"], env)
    run(["scripts/train_yolo.py", "--scratch", "--epochs", "1", "--batch", "8", "--imgsz", "320",
         "--workers", "0"], env)
    out = run(["eval/evaluate.py", "--examples", "2"], env)
    assert "test_cross" in out and "classic" in out and "yolo" in out
    run(["eval/robustness.py", "--limit", "6", "--severities", "2"], env)
    img = next((root / "data" / "rdd" / "images" / "test_cross").glob("*.jpg"))
    run(["scripts/predict.py", str(img), "--method", "classic"], env)
    run(["scripts/predict.py", str(root / "data" / "synthetic_dashcam.mp4"), "--method", "classic"], env)

    # app handlers without opening a browser
    code = (
        "import app, cv2\n"
        "from roadscan.pipeline import available_detectors\n"
        "app.DETS.update(available_detectors()); app.build()\n"
        f"rgb = cv2.cvtColor(cv2.imread(r'{img}'), cv2.COLOR_BGR2RGB)\n"
        "a, b, md, rows = app.run_photo(rgb, 'both', 0.25); assert a is not None and b is not None\n"
        f"v = app.run_video(r'{root / 'data' / 'synthetic_dashcam.mp4'}', 'classic', 0.3, 10)\n"
        "assert v[0] and v[5]; print('app ok', md.replace(chr(10), ' '))\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, text=True,
                       encoding="utf-8", errors="replace", capture_output=True, timeout=600)
    print(r.stdout[-500:])
    if r.returncode:
        print(r.stderr[-3000:])
        raise SystemExit("FAILED: app handlers")

    res = root / "results"
    for f in ["evaluation.md", "robustness.md", "corruption_examples.jpg",
              "predictions_classic_test_cross.csv", "predict/detections.csv",
              "predict/synthetic_dashcam/annotated.mp4", "predict/synthetic_dashcam/damages.csv",
              "predict/synthetic_dashcam/segments.csv"]:
        assert (res / f).exists(), f
    assert any((res / "examples").glob("*.jpg"))
    print(f"\nE2E SMOKE TEST PASSED (artifacts in {root})")


if __name__ == "__main__":
    main()
