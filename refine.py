"""Step 4 (optional): refine the localized poses by rendering and matching with EDM."""
import json

import numpy as np
from tqdm import tqdm

from recoloc.config import argument_parser, load_config, seed_everything
from recoloc.dataset import SceneData
from recoloc.gaussians import Gaussians
from recoloc.pose import pose_error, summarize
from recoloc.refinement import Refiner, load_edm


def main():
    parser = argument_parser(__doc__)
    parser.add_argument("--tiny", action="store_true", help="refine the poses of Tiny-ReCoLoc")
    args = parser.parse_args()
    config = load_config(args.config)
    settings = config.refinement
    if settings.iterations == 0:
        parser.error(f"{args.config} does not use pose refinement")
    suffix = "_tiny" if args.tiny else ""
    seed_everything(config.seed)
    matcher = load_edm()
    for name in args.scenes or config.scenes:
        scene = SceneData(config, name)
        gaussians = Gaussians(scene.output / "gaussians.ply")
        refiner = Refiner(gaussians, matcher, settings, float(config.reconstruction.white_background))
        initial = json.loads((scene.output / f"poses{suffix}.json").read_text())["queries"]
        queries, errors = [], []
        for view, query in zip(tqdm(scene.query, desc=f"{config.dataset}/{name}"), initial):
            assert query["image"] == view.name
            intrinsics = view.intrinsics(settings.width, settings.height)
            pose = refiner.refine(scene.image(view), intrinsics, np.array(query["w2c"], dtype=np.float32))
            errors.append(pose_error(pose, view.w2c))
            queries.append(dict(image=view.name, error_cm=errors[-1][0], error_deg=errors[-1][1],
                                w2c=pose.tolist()))
        summary = summarize(errors, config.thresholds)
        print(json.dumps(summary))
        output = dict(summary=summary, queries=queries)
        (scene.output / f"poses{suffix}_refined.json").write_text(json.dumps(output))


if __name__ == "__main__":
    main()
