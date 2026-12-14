# VLM feature-extraction evaluation

Model: `qwen/qwen3.8-27b` · drawings scored: 19 of 19 (labelled, from `generate_test_drawings.py`)

| Mode | Precision | Recall | F1 | Exact match | TP | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| geometry | 97.0% | 92.9% | 94.9% | 68.4% | 65 | 2 | 5 |
| annotation | 94.4% | 95.7% | 95.0% | 68.4% | 67 | 4 | 3 |
| union | 94.4% | 95.7% | 95.0% | 68.4% | 67 | 4 | 3 |

Title block: material 100.0%, tolerance 100.0% (19 drawings)

## Per-feature recall (union)

| Feature | Found | False positives |
| --- | --- | --- |
| Boss | 1/1 | 0 |
| Chamfer | 14/14 | 1 |
| Contour_3D | 1/1 | 0 |
| Counterbore | 4/4 | 0 |
| Countersink | 1/1 | 0 |
| Engraved_Mark | 1/1 | 0 |
| Face | 9/12 | 0 |
| Fillet | 3/3 | 3 |
| Gear_Teeth | 1/1 | 0 |
| Groove | 3/3 | 0 |
| Hole | 12/12 | 0 |
| Keyway | 4/4 | 0 |
| Knurl | 1/1 | 0 |
| Pocket | 1/1 | 0 |
| Slot | 1/1 | 0 |
| Spline | 1/1 | 0 |
| Step | 5/5 | 0 |
| Taper | 1/1 | 0 |
| Thread | 3/3 | 0 |

## Per drawing (union)

| Drawing | Missed | False positives |
| --- | --- | --- |
| boss_with_spotface.png | — | — |
| cam_profile_disc.png | — | Chamfer |
| engraved_id_plate.png | — | — |
| flange_plate.png | — | — |
| flanged_bushing.png | — | — |
| gear_blank.png | Face | Fillet |
| hex_bolt.png | — | — |
| internally_threaded_bushing.png | — | — |
| keyed_shaft.png | — | Fillet |
| knurled_grip_handle.png | — | — |
| mounting_bracket.png | — | — |
| pocketed_housing.png | — | — |
| precision_dowel_pin.png | Face | — |
| sealed_housing_cover.png | — | Fillet |
| splined_shaft.png | — | — |
| stepped_shaft_with_retaining_groove.png | — | — |
| tapered_sleeve.png | — | — |
| threaded_shaft_with_relief_groove.png | — | — |
| v_belt_pulley.png | Face | — |
