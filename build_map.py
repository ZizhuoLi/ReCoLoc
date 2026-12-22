"""Step 2: build the ReCoLoc and Tiny-ReCoLoc maps from a trained 3DGS."""
import torch

from recoloc.compression import compress, storage
from recoloc.config import argument_parser, load_config, seed_everything
from recoloc.dataset import SceneData
from recoloc.gaussians import Gaussians
from recoloc.mapping import build_map
from recoloc.observations import collect_observations
from recoloc.superpoint import SuperPoint


def main():
    args = argument_parser(__doc__).parse_args()
    config = load_config(args.config)
    extractor = SuperPoint(config.mapping.num_keypoints).cuda().eval()
    for name in args.scenes or config.scenes:
        print(f"[{config.dataset}/{name}]")
        seed_everything(config.seed)
        scene = SceneData(config, name)
        gaussians = Gaussians(scene.output / "gaussians.ply")
        cache = scene.output / "descriptors.npy"
        try:
            observations = collect_observations(scene, gaussians, extractor, config.mapping, cache)
            landmark_map, mean_descriptor = build_map(
                observations, gaussians, config.mapping, config.localization.min_similarity, config.seed)
        finally:
            observations = None  # an open cache keeps its disk space
            cache.unlink(missing_ok=True)
        tiny_map = compress(landmark_map, mean_descriptor, config.mapping.tiny_dim)
        for filename, content in (("map.pt", landmark_map), ("map_tiny.pt", tiny_map)):
            torch.save(content, scene.output / filename)
            print(f"{scene.output / filename}: {len(content['indices'])} landmarks, {storage(content):.2f} MiB")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
