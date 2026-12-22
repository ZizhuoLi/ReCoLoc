"""Step 1: train an RGB 3DGS for each scene."""
from recoloc.config import argument_parser, load_config, seed_everything
from recoloc.dataset import SceneData
from recoloc.reconstruction import reconstruct


def main():
    args = argument_parser(__doc__).parse_args()
    config = load_config(args.config)
    for name in args.scenes or config.scenes:
        print(f"[{config.dataset}/{name}]")
        seed_everything(config.seed)
        scene = SceneData(config, name)
        path = scene.output / "gaussians.ply"
        if path.exists():
            print(f"{path} exists, delete it to train again")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        reconstruct(scene, config.reconstruction, path)


if __name__ == "__main__":
    main()
