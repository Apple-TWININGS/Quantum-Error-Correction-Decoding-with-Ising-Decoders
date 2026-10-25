"""Give each AI-side run a short digit-free macro key (LaTeX control sequences cannot contain
digits, and '200k' would otherwise expand to 'TwoZeroZerok')."""

import json
from pathlib import Path

KEYS = {
    "d9-fast-100k-gpu": "DNineFastSmall",
    "d9-fast-400k-gpu": "DNineFastLarge",
    "d13-accurate-200k-gpu": "DThirteenAccMedium",
    "d13-accurate-400k-gpu": "DThirteenAccLarge",
    "d13-fast-200k-gpu": "DThirteenFastMedium",
    "d13-fast-400k-gpu": "DThirteenFastLarge",
    "color-d9-200k-gpu": "ColorDNineLarge",
    "color-d9-smoke-gpu": "ColorDNineSmall",
    "color-d13-200k-gpu": "ColorDThirteenLarge",
    "color-d13-50k-gpu": "ColorDThirteenLarge",
    "d13-acc-p6": "DThirteenAccLargeHighP",
    "d17-acc-p6": "DSeventeenAccLargeHighP",
    "d17-fast-p6": "DSeventeenFastLargeHighP",
    "d21-acc-p6": "DTwentyOneAccLargeHighPSmall",
    "d21-acc-p6-100k": "DTwentyOneAccLargeHighPMedium",
    "d21-acc-p6-200k": "DTwentyOneAccLargeHighP",
}

for name in ("nv_ai_side.json", "nv_color_ai.json"):
    path = Path("results") / name
    if not path.exists():
        continue
    runs = json.loads(path.read_text(encoding="utf-8"))
    tagged = 0
    for run in runs:
        key = KEYS.get(run.get("label"))
        if key:
            run["macro_key"] = key
            tagged += 1
    path.write_text(json.dumps(runs, indent=2), encoding="utf-8")
    print(f"{name}: tagged {tagged}/{len(runs)}")
