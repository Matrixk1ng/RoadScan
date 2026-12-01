# RoadScan: teammate testing guide

About 15 minutes. Works on Windows, macOS and Linux. No GPU needed to test the demo.

---

## 1. Get the code and install

Unzip `roadscan.zip`. Open a terminal in the folder that contains `app.py`
(in VS Code: File > Open Folder on that same folder).

```bash
python -m venv .venv
```

On macOS use `python3 -m venv .venv`. Activate it:

| OS | Command |
|---|---|
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |
| Windows (cmd) | `.venv\Scripts\activate.bat` |
| macOS / Linux | `source .venv/bin/activate` |

```bash
pip install -r requirements.txt
```

## 2. Check the install (3 minutes)

```bash
python -m pytest -q tests
python tests/e2e_smoke.py
```

✅ Expect `17 passed`, then `E2E SMOKE TEST PASSED`. The smoke test trains tiny models on fake
roads, so its accuracy numbers mean nothing. It only proves every script runs on your laptop.

## 3. Get the trained models and test images

Obinna trains the real models. From the team drive, copy:

- `yolo_best.pt` and `classic_svm.joblib` into the `models/` folder
- the `test_images/` folder anywhere (US road photos neither model saw during training)
- `test_videos/` if shared (dashcam clips)

If you have not received them yet, you can still click around the app with synthetic data:
`python scripts/make_synthetic.py` then use `data/synthetic_dashcam.mp4` and any image in
`data/synthetic_rdd/`.

## 4. Run the demo

```bash
python app.py
```

✅ The terminal prints `[app] methods: ['yolo', 'classic']` and a browser tab opens at
http://127.0.0.1:7860 (open it by hand if not).

---

## 5. Test checklist

Mark ✅ / ❌ and add notes. "Correct" means the right damage type with a box roughly on it.

### Photo tab

| # | Test | Result | Notes |
|---|---|---|---|
| 1 | Photo with an obvious pothole, method `yolo`. Pothole found? | | |
| 2 | Same photo, method `classic`. Pothole found? | | |
| 3 | Same photo, method `both`. Two results side by side? | | |
| 4 | Photo with a long crack along the lane. Labelled longitudinal crack? | | |
| 5 | Photo with a crack across the lane. Labelled transverse crack? | | |
| 6 | Photo with a patch of web-like cracks. Labelled alligator crack? | | |
| 7 | Clean road photo. No (or very few) detections, condition 85+? | | |
| 8 | Photo with lane markings, manholes or shadows. Any false detections? | | |
| 9 | Move the confidence slider from 0.25 to 0.6. Fewer, more confident boxes? | | |
| 10 | Which method looked better overall on 10 photos? (count wins) | | |
| 11 | ms per image shown for each method | | |

### Dashcam video tab

| # | Test | Result | Notes |
|---|---|---|---|
| 12 | Upload a clip, method `yolo`, Scan video. Annotated video plays? | | |
| 13 | Same pothole keeps the same `#id` across frames? | | |
| 14 | "Unique damages" count roughly matches what you see? | | |
| 15 | Thumbnails show the actual damage? | | |
| 16 | Condition per stretch drops where the road is worse? | | |
| 17 | Repair report CSV downloads and opens? | | |

### Your own photo (optional, the best test)

| # | Test | Result | Notes |
|---|---|---|---|
| 18 | A phone photo of a real road near you (passenger seat only, never while driving) | | |

---

## 6. Send back

1. Your checklist (copy the markdown or a photo).
2. Laptop and OS, and the ms per image numbers.
3. 2 or 3 screenshots of good results and 2 or 3 of failures. Failures are useful for the report.

## Troubleshooting

| Problem | Fix |
|---|---|
| `no yolo model at models/yolo_best.pt` | Copy the shared model files into `models/` (step 3) |
| Browser does not open | Go to http://127.0.0.1:7860 manually |
| Port in use | `python app.py --port 7861` |
| Video result does not play | Download it from the video box and open it locally. Tell Obinna your OS |
| Slow video | Lower "Max seconds to analyse". CPU-only laptops run about 1 to 5 frames per second with YOLO |
| PowerShell blocks Activate.ps1 | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use cmd |
| Red import errors in VS Code | Open the folder that contains `app.py`, not the one above it |
