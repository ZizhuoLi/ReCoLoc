"""Step 3: localize the query images by direct 2D-3D matching."""
import json

import torch
from tqdm import tqdm

from recoloc.config import argument_parser, load_config, seed_everything
from recoloc.dataset import SceneData
from recoloc.localizer import Localizer
from recoloc.pose import pose_error, summarize
from recoloc.superpoint import SuperPoint


def main():
    parser = argument_parser(__doc__)
    parser.add_argument("--tiny", action="store_true", help="use the compressed map (Tiny-ReCoLoc)")
    args = parser.parse_args()
    config = load_config(args.config)
    suffix = "_tiny" if args.tiny else ""
    seed_everything(config.seed)
    extractor = SuperPoint(config.localization.num_keypoints).cuda().eval()
    for name in args.scenes or config.scenes:
        scene = SceneData(config, name)
        landmark_map = torch.load(scene.output / f"map{suffix}.pt", map_location="cpu", weights_only=True)
        localizer = Localizer(landmark_map, extractor, config.localization, config.mapping.radius)
        queries, errors = [], []
        for view in tqdm(scene.query, desc=f"{config.dataset}/{name}"):
            result = localizer.localize(scene.image(view), view.intrinsics())
            errors.append(pose_error(result["pose"], view.w2c))
            queries.append(dict(image=view.name, error_cm=errors[-1][0], error_deg=errors[-1][1],
                                inliers=result["inliers"], matches=result["matches"], w2c=result["pose"].tolist()))
        summary = summarize(errors, config.thresholds)
        print(json.dumps(summary))
        output = dict(summary=summary, queries=queries)
        (scene.output / f"poses{suffix}.json").write_text(json.dumps(output))


if __name__ == "__main__":
    main()
