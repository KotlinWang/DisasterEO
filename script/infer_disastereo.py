import argparse
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
sys.path.append(ROOT_DIR)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a completed DisasterEO checkpoint. This post-training "
            "command reads target annotations and is never called by training."
        )
    )
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--train-list", required=True)
    parser.add_argument("--val-list", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--config",
        help="Resolved training YAML; required for non-default experiment variants.",
    )
    parser.add_argument("--output-dir", default="./inference_results")
    parser.add_argument(
        "--target-events",
        nargs="*",
        default=["hawaii", "libya", "marshall"],
        help="Event filename prefixes. Pass no values to evaluate every sample.",
    )
    parser.add_argument(
        "--backbone",
        default=None,
    )
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument(
        "--post-disaster-evidence",
        choices=["optical_sar", "optical", "sar"],
        default=None,
    )
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--use-tta", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    import yaml

    from disastereo.inference import (
        DisasterEOInference,
        read_sample_list,
        select_event_samples,
    )

    config = {}
    if args.config:
        with open(args.config, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

    sample_names = read_sample_list(args.train_list) + read_sample_list(args.val_list)
    sample_names = select_event_samples(sample_names, args.target_events)
    inference = DisasterEOInference(
        dataset_root=args.dataset_root,
        sample_names=sample_names,
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        backbone=args.backbone
        or config.get("backbone", "resnet18.fb_swsl_ig1b_ft_in1k"),
        hidden_dim=args.hidden_dim or config.get("hidden_dim", 128),
        num_workers=args.num_workers,
        use_tta=args.use_tta,
        dataset_dir=args.dataset_dir
        or config.get("dataset_dir", "DisasterSet"),
        post_disaster_evidence=args.post_disaster_evidence
        or config.get("post_disaster_evidence", "optical_sar"),
        damagenet_components=config.get("damagenet_components"),
    )
    inference.run()


if __name__ == "__main__":
    main()
