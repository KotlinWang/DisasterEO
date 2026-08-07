import argparse
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
sys.path.append(ROOT_DIR)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate DisasterEO on the independent Southern California case."
    )
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--sample-list", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="./inference_results/local_case")
    parser.add_argument("--backbone", default="pvt_v2_b3.in1k")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--use-tta", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    from disastereo.inference import DisasterEOInference, read_sample_list

    inference = DisasterEOInference(
        dataset_root=args.dataset_root,
        sample_names=read_sample_list(args.sample_list),
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        backbone=args.backbone,
        local_case=True,
        hidden_dim=args.hidden_dim,
        num_workers=args.num_workers,
        use_tta=args.use_tta,
    )
    inference.run()


if __name__ == "__main__":
    main()
