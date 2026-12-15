# VLM feature-extraction evaluation

Model: `claude-opus-5-5` · drawings scored: 19 of 19 (labelled, from `generate_test_drawings.py`)

| Mode | Precision | Recall | F1 | Exact match | TP | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| geometry | 95.9% | 100.0% | 97.9% | 84.2% | 70 | 3 | 0 |
| annotation | 97.2% | 100.0% | 98.6% | 89.5% | 70 | 2 | 0 |
| union | 95.9% | 100.0% | 97.9% | 84.2% | 70 | 3 | 0 |

Title block: material 100.0% (19 drawings), tolerance 100.0% (19 drawings)

Tokens: 235,695 input, 17,782 output (≈ $1.30)

## Counting and localization

Countable features: Hole, Counterbore, Countersink, Slot, Pocket, Keyway, Boss. A box matches a true instance if its centre lies inside one of the instance's view boxes.

| Mode | Count accuracy | Count MAE | Drawings with all counts right | Box precision | Box recall | Box F1 | Mean IoU | IoU ≥ 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| geometry | 100.0% | 0.00 | 100.0% | 100.0% | 100.0% | 100.0% | 0.94 | 100.0% |
| annotation | 100.0% | 0.00 | 100.0% | 100.0% | 100.0% | 100.0% | 0.92 | 100.0% |
| union | 100.0% | 0.00 | 100.0% | 100.0% | 100.0% | 100.0% | 0.93 | 100.0% |

| Feature (union) | True instances | Predicted | Matched |
| --- | --- | --- | --- |
| Boss | 1 | 1 | 1 |
| Counterbore | 8 | 8 | 8 |
| Countersink | 2 | 2 | 2 |
| Hole | 28 | 28 | 28 |
| Keyway | 4 | 4 | 4 |
| Pocket | 1 | 1 | 1 |
| Slot | 1 | 1 | 1 |

### Sizes read from callouts

For each located instance, every size its callout states (Ø, depth, length, width, height, THRU) is checked: right within 1 %, wrong, or not read.

| Mode | Ø | Depth | Length | Width | Height | THRU | All sizes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| geometry | 39/39 | 13/13 | 3/3 | 6/6 | 1/1 | 28/28 | 90/90 (100.0%) |
| annotation | 39/39 | 13/13 | 3/3 | 6/6 | 1/1 | 28/28 | 90/90 (100.0%) |
| union | 39/39 | 13/13 | 3/3 | 6/6 | 1/1 | 28/28 | 90/90 (100.0%) |

| Drawing (union) | True counts | Predicted counts |
| --- | --- | --- |
| boss_with_spotface.png | Boss 1, Counterbore 1, Hole 1 | Boss 1, Counterbore 1, Hole 1 |
| cam_profile_disc.png | Hole 1, Keyway 1 | Hole 1, Keyway 1 |
| engraved_id_plate.png | Hole 4 | Hole 4 |
| flange_plate.png | Counterbore 2, Countersink 2, Hole 4 | Counterbore 2, Countersink 2, Hole 4 |
| flanged_bushing.png | Counterbore 1, Hole 1 | Counterbore 1, Hole 1 |
| gear_blank.png | Hole 1, Keyway 1 | Hole 1, Keyway 1 |
| internally_threaded_bushing.png | Hole 1 | Hole 1 |
| keyed_shaft.png | Keyway 1 | Keyway 1 |
| mounting_bracket.png | Hole 2, Slot 1 | Hole 2, Slot 1 |
| pocketed_housing.png | Counterbore 4, Hole 4, Pocket 1 | Counterbore 4, Hole 4, Pocket 1 |
| sealed_housing_cover.png | Hole 7 | Hole 7 |
| tapered_sleeve.png | Hole 1 | Hole 1 |
| v_belt_pulley.png | Hole 1, Keyway 1 | Hole 1, Keyway 1 |

## Per-feature recall (union)

| Feature | Found | False positives |
| --- | --- | --- |
| Boss | 1/1 | 0 |
| Chamfer | 14/14 | 0 |
| Contour_3D | 1/1 | 0 |
| Counterbore | 4/4 | 0 |
| Countersink | 1/1 | 0 |
| Eccentric | — | 1 |
| Engraved_Mark | 1/1 | 0 |
| Face | 12/12 | 0 |
| Fillet | 3/3 | 0 |
| Gear_Teeth | 1/1 | 0 |
| Groove | 3/3 | 0 |
| Hole | 12/12 | 0 |
| Keyway | 4/4 | 0 |
| Knurl | 1/1 | 0 |
| Pocket | 1/1 | 0 |
| Slot | 1/1 | 1 |
| Spline | 1/1 | 0 |
| Step | 5/5 | 0 |
| Taper | 1/1 | 0 |
| Thread | 3/3 | 0 |
| Undercut | — | 1 |

## Per drawing (union)

| Drawing | Missed | False positives |
| --- | --- | --- |
| boss_with_spotface.png | — | — |
| cam_profile_disc.png | — | Eccentric |
| engraved_id_plate.png | — | — |
| flange_plate.png | — | — |
| flanged_bushing.png | — | — |
| gear_blank.png | — | — |
| hex_bolt.png | — | — |
| internally_threaded_bushing.png | — | — |
| keyed_shaft.png | — | Slot |
| knurled_grip_handle.png | — | — |
| mounting_bracket.png | — | — |
| pocketed_housing.png | — | — |
| precision_dowel_pin.png | — | — |
| sealed_housing_cover.png | — | — |
| splined_shaft.png | — | — |
| stepped_shaft_with_retaining_groove.png | — | Undercut |
| tapered_sleeve.png | — | — |
| threaded_shaft_with_relief_groove.png | — | — |
| v_belt_pulley.png | — | — |
