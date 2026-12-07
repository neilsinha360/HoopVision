"""Command-line entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from .annotation import annotate_manifest, extract_frames
from .diagram import create_method_diagram
from .evaluation import run_evaluation
from .pipeline import run_analysis
from .synthetic import generate_synthetic_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hoopvision")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser("analyze", help="Run pretrained models on one video")
    analyze.add_argument("video", type=Path)
    analyze.add_argument("--output", type=Path, default=Path("outputs"))
    analyze.add_argument("--shooting-side", choices=("left", "right"), default="right")
    analyze.add_argument("--release-frame", type=int)
    analyze.add_argument("--shot-start", type=int, default=0)
    analyze.add_argument("--shot-end", type=int)
    analyze.add_argument("--window", type=int, default=5)
    analyze.add_argument("--pose-weights", default="yolo11n-pose.pt")
    analyze.add_argument("--detector-weights", default="yolo11n.pt")
    analyze.add_argument("--device", default="auto", help="auto, mps, cpu, cuda, or device index")
    analyze.add_argument("--image-size", type=int, default=960)
    analyze.add_argument("--pose-confidence", type=float, default=0.25)
    analyze.add_argument("--ball-confidence", type=float, default=0.10)
    analyze.add_argument("--fit-method", choices=("least_squares", "ransac"), default="ransac")

    synthetic = subparsers.add_parser(
        "generate-synthetic", help="Create synthetic smoke-test inputs"
    )
    synthetic.add_argument("--output", type=Path, default=Path("outputs/synthetic"))

    evaluate = subparsers.add_parser(
        "evaluate", help="Evaluate predictions against human-reviewed labels"
    )
    evaluate.add_argument("--ground-truth", type=Path, required=True)
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--windows", type=int, nargs="+", default=[1, 3, 5, 9])
    evaluate.add_argument("--keypoint-confidence", type=float, default=0.25)

    extract = subparsers.add_parser(
        "extract-frames", help="Extract evenly spaced annotation frames"
    )
    extract.add_argument("video", type=Path)
    extract.add_argument("--output", type=Path, required=True)
    extract.add_argument("--count", type=int, default=50)

    annotate = subparsers.add_parser("annotate", help="Manually label extracted frames")
    annotate.add_argument("--manifest", type=Path, required=True)
    annotate.add_argument("--output", type=Path, required=True)

    diagram = subparsers.add_parser("diagram", help="Generate the presentation method diagram")
    diagram.add_argument(
        "--output", type=Path, default=Path("outputs/presentation/method_pipeline.png")
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "analyze":
        output = run_analysis(
            args.video,
            args.output,
            shooting_side=args.shooting_side,
            release_frame=args.release_frame,
            shot_start=args.shot_start,
            shot_end=args.shot_end,
            smoothing_window=args.window,
            pose_weights=args.pose_weights,
            detector_weights=args.detector_weights,
            device=args.device,
            image_size=args.image_size,
            pose_confidence=args.pose_confidence,
            ball_confidence=args.ball_confidence,
            fit_method=args.fit_method,
        )
    elif args.command == "generate-synthetic":
        output = generate_synthetic_dataset(args.output)
    elif args.command == "evaluate":
        output = run_evaluation(
            args.ground_truth,
            args.predictions,
            args.output,
            tuple(args.windows),
            args.keypoint_confidence,
        )
    elif args.command == "extract-frames":
        output = extract_frames(args.video, args.output, args.count)
    elif args.command == "annotate":
        output = annotate_manifest(args.manifest, args.output)
    else:
        output = create_method_diagram(args.output)
    print(output)


if __name__ == "__main__":
    main()
