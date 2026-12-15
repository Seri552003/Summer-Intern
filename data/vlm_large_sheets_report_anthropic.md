# Large sheets: whole sheet vs tiles

Model: `claude-opus-5-5` · 1 sheet(s) of 3 x 3 labelled drawings at full size (5259 x 3720 px each).

*Whole*: the sheet is sent as one image (downscaled to fit). *Tiled*: an overview plus overlapping full-resolution tiles; the overview decides what is counted and each tile box sharpens its overview box. *Tiles only*: the same reads, counted from the tiles alone (no extra requests); a tile that holds only a part's second view counts its features again.

| Method | Requests | Count accuracy | Count MAE | Box precision | Box recall | Box F1 | Mean IoU | Tokens (in / out) | Est. cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| whole | 1 | 100.0% | 0.00 | 100.0% | 100.0% | 100.0% | 0.81 | 6,757 / 1,571 | $0.06 |
| tiled | 13 | 100.0% | 0.00 | 100.0% | 100.0% | 100.0% | 0.90 | 83,161 / 7,060 | $0.47 |
| tiles only | (same) | 40.0% | 1.40 | 76.7% | 100.0% | 86.8% | 0.91 | (same) | (same) |

Tile boxes not confirmed by the overview (not counted; shown on the dashboard for checking): 7, of which 0 on a true instance the counted boxes missed.

| Sheet | True counts | Whole sheet | Tiled |
| --- | --- | --- | --- |
| sheet_1 | Boss 1, Counterbore 4, Countersink 2, Hole 13, Keyway 3 | Boss 1, Counterbore 4, Countersink 2, Hole 13, Keyway 3 | Boss 1, Counterbore 4, Countersink 2, Hole 13, Keyway 3 |

| Feature | True instances | Found whole (matched) | Found tiled (matched) |
| --- | --- | --- | --- |
| Boss | 1 | 1 (1) | 1 (1) |
| Counterbore | 4 | 4 (4) | 4 (4) |
| Countersink | 2 | 2 (2) | 2 (2) |
| Hole | 13 | 13 (13) | 13 (13) |
| Keyway | 3 | 3 (3) | 3 (3) |

Sheets: sheet_1 = boss_with_spotface.png, cam_profile_disc.png, engraved_id_plate.png, flange_plate.png, flanged_bushing.png, gear_blank.png, hex_bolt.png, internally_threaded_bushing.png, keyed_shaft.png
