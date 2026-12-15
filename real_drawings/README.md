# Real drawings

Put your own drawings here (scans, photos of prints, hand sketches, PDF
exports) to measure the extractor on real data, not only on the synthetic set.

## 1. Add the drawings

Copy the files into this folder: PNG, JPG or PDF (first page is read).

## 2. Write the labels

Copy `labels.example.json` to `labels.json` and write one entry per file,
using the file name as the key:

| Field | Needed | What to write |
| --- | --- | --- |
| `features` | yes | every feature the part has, using the names in `week1/feature_vocab.py` |
| `acceptable` | no | features that are also correct but not required (e.g. `Turning` on a shaft) |
| `equivalent` | no | other names that count for a feature, e.g. `{"Thread": ["Internal_Thread"]}` |
| `material`, `tolerance` | no | what the title block says, e.g. `"Steel"`, `"0.1mm"`; leave out if not shown |
| `counts` | no | how many of each countable feature: Hole, Counterbore, Countersink, Slot, Pocket, Keyway, Boss |

Count physical features, not views: a hole drawn in two views is one hole.
A counterbored hole counts as one Hole and one Counterbore. Boxes are not
needed; with counts only, the report scores counts and leaves box columns as "—".

## 3. Run (from `week1`, Command Prompt)

```bat
python evaluate_extraction.py --provider anthropic --tiling auto --images ..\real_drawings --labels ..\real_drawings\labels.json --out ..\data\vlm_eval_real_results.json --report ..\data\vlm_eval_real_report.md
```

`--tiling auto` reads large scans (long side of 3000 px or more) in tiles.
Each drawing costs about $0.07 with Claude Opus 5.5 (two passes), more if it is tiled.
