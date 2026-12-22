"""Step 5: print the results of a dataset, per scene and averaged over scenes."""
import json
from pathlib import Path

import numpy as np

from recoloc.config import argument_parser, load_config

VARIANTS = {"ReCoLoc": "poses", "Tiny-ReCoLoc": "poses_tiny",
            "ReCoLoc (PR)": "poses_refined", "Tiny-ReCoLoc (PR)": "poses_tiny_refined"}


def main():
    args = argument_parser(__doc__).parse_args()
    config = load_config(args.config)
    for variant, filename in VARIANTS.items():
        rows = {}
        for name in args.scenes or config.scenes:
            path = Path(config.paths.output.format(scene=name)) / f"{filename}.json"
            if path.exists():
                summary = json.loads(path.read_text())["summary"]
                rows[name] = [summary["median_cm"], summary["median_deg"], *summary["recall"].values()]
        if not rows:
            continue
        header = ["cm", "deg"] + [f"{t}cm/{r}deg" for t, r in config.thresholds]
        print(f"\n{variant} on {config.dataset} ({len(rows)} of {len(config.scenes)} scenes)")
        print(f"{'scene':<18}" + "".join(f"{column:>12}" for column in header))
        rows["average"] = np.mean(list(rows.values()), axis=0)
        for name, values in rows.items():
            print(f"{name:<18}" + "".join(f"{value:>12.2f}" for value in values))


if __name__ == "__main__":
    main()
