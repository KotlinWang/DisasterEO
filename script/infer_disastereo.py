import argparse
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
sys.path.append(ROOT_DIR)


def parse_args():
    parser = argparse.ArgumentParser(description="Run DisasterEO inference.")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--train-list", required=True)
    parser.add_argument("--val-list", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="./inference_results")
    parser.add_argument(
        "--target-events",
        nargs="*",
        default=["hawaii", "libya", "marshall"],
        help="Event filename prefixes. Pass no values to evaluate every sample.",
    )
    parser.add_argument(
        "--backbone",
        default="resnet18.fb_swsl_ig1b_ft_in1k",
    )
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--use-tta", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    from disastereo.inference import (
        DisasterEOInference,
        read_sample_list,
        select_event_samples,
    )

    sample_names = read_sample_list(args.train_list) + read_sample_list(args.val_list)
    sample_names = select_event_samples(sample_names, args.target_events)
    inference = DisasterEOInference(
        dataset_root=args.dataset_root,
        sample_names=sample_names,
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        backbone=args.backbone,
        hidden_dim=args.hidden_dim,
        num_workers=args.num_workers,
        use_tta=args.use_tta,
    )
    inference.run()


if __name__ == "__main__":
    main()
