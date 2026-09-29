from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from training.config import TrainingConfig
from training.demo import create_demo_dataset
from training.engine import calibrate_checkpoint, evaluate_checkpoint, export_model, train_model
from training.humtrans import import_humtrans_subset
from training.gtsinger import merge_training_indexes, prepare_gtsinger_low_dataset
from training.hybrid import compare_neural_and_hybrid
from training.manifest import validate_manifest
from training.max_humtrans import prepare_max_humtrans_dataset
from training.mir_qbsh import prepare_mir_qbsh_low_dataset
from training.mtg_qbsh import prepare_mtg_qbsh_pseudo_dataset
from training.octave_fusion import benchmark_octave_fusion
from training.pitch_benchmark import benchmark_pitch_estimators
from training.pitch_voicing_ensemble import benchmark_pitch_voicing_ensemble
from training.prepare import prepare_dataset
from training.subgroup_report import evaluate_gender_subgroups
from training.voicing_benchmark import benchmark_voicing_gate
from training.voicing_finetune import fine_tune_voicing_head
from training.voicing_refiner import train_voicing_refiner


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HTI vocal transcription training pipeline")
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("make-demo", help="create a synthetic smoke-test dataset")
    demo.add_argument("--output-dir", required=True)

    humtrans = commands.add_parser(
        "import-humtrans", help="download a real, speaker-disjoint HumTrans subset"
    )
    humtrans.add_argument("--output-dir", required=True)
    humtrans.add_argument("--train-per-performer", type=int, default=10)
    humtrans.add_argument("--eval-per-performer", type=int, default=5)
    humtrans.add_argument("--seed", type=int, default=20_260_927)
    humtrans.add_argument(
        "--corrected-label-dir",
        help="directory containing filtered_train/valid/test.zip correction archives",
    )
    humtrans.add_argument(
        "--correction-source-revision",
        help="source repository commit recorded in dataset metadata",
    )

    validate = commands.add_parser("validate", help="validate paths, rights, labels, and splits")
    validate.add_argument("--manifest", required=True)

    prepare = commands.add_parser("prepare", help="normalize audio and create frame targets")
    prepare.add_argument("--manifest", required=True)
    prepare.add_argument("--output-dir", required=True)
    prepare.add_argument("--config", default="configs/vocal_v1.json")

    maximum = commands.add_parser(
        "prepare-max-humtrans",
        help="stream all corrected training-speaker HumTrans items into a prepared cache",
    )
    maximum.add_argument("--output-dir", required=True)
    maximum.add_argument("--corrected-label-dir", required=True)
    maximum.add_argument("--reference-index", required=True)
    maximum.add_argument("--config", default="configs/vocal_humtrans_max_v2.json")
    maximum.add_argument("--max-train-per-performer", type=int, default=0)
    maximum.add_argument("--workers", type=int, default=4)
    maximum.add_argument(
        "--wav-archive",
        help="local all_wav.zip path; avoids one remote range request per recording",
    )
    maximum.add_argument(
        "--include-evaluation-speakers",
        action="store_true",
        help="train on non-evaluation recordings from validation/test performers",
    )
    maximum.add_argument(
        "--discard-train-audio",
        action="store_true",
        help="delete normalized train WAV files after feature extraction to save space",
    )

    gtsinger = commands.add_parser(
        "prepare-gtsinger-low",
        help="download and prepare selected male low-register GTSinger examples",
    )
    gtsinger.add_argument("--output-dir", required=True)
    gtsinger.add_argument("--config", default="configs/vocal_humtrans_all_v4_factorized.json")
    gtsinger.add_argument("--max-per-performer", type=int, default=200)
    gtsinger.add_argument("--workers", type=int, default=4)
    gtsinger.add_argument(
        "--speaker",
        action="append",
        help="repository prefix such as Italian/IT-Bass-1; repeat for multiple speakers",
    )

    mir_qbsh = commands.add_parser(
        "prepare-mir-qbsh-low",
        help="prepare performer-disjoint, low-register real humming examples",
    )
    mir_qbsh.add_argument("--source-dir", required=True)
    mir_qbsh.add_argument("--output-dir", required=True)
    mir_qbsh.add_argument("--config", default="configs/vocal_mir_qbsh_low_v6.json")
    mir_qbsh.add_argument("--workers", type=int, default=8)
    mir_qbsh.add_argument("--holdout-fraction", type=float, default=0.15)
    mir_qbsh.add_argument("--median-midi-min", type=float, default=36.0)
    mir_qbsh.add_argument("--median-midi-max", type=float, default=55.0)
    mir_qbsh.add_argument("--lower-decile-midi-max", type=float, default=55.0)
    mir_qbsh.add_argument("--sampling-weight", type=float, default=0.10)

    mtg_qbsh = commands.add_parser(
        "prepare-mtg-qbsh-pseudo",
        help="prepare laptop-microphone queries with teacher/YIN consensus labels",
    )
    mtg_qbsh.add_argument("--source-dir", required=True)
    mtg_qbsh.add_argument("--output-dir", required=True)
    mtg_qbsh.add_argument("--checkpoint", required=True)
    mtg_qbsh.add_argument("--config", default="configs/vocal_mtg_distilled_v7.json")
    mtg_qbsh.add_argument("--device", default="cpu")
    mtg_qbsh.add_argument("--median-midi-min", type=float, default=48.0)
    mtg_qbsh.add_argument("--median-midi-max", type=float, default=65.0)
    mtg_qbsh.add_argument("--holdout-fraction", type=float, default=0.20)

    merge = commands.add_parser(
        "merge-indexes", help="merge a base prepared index with train-only additions"
    )
    merge.add_argument("--base-index", required=True)
    merge.add_argument("--additional-index", action="append", required=True)
    merge.add_argument("--output", required=True)

    train = commands.add_parser("train", help="train the vocal pitch/voicing/onset model")
    train.add_argument("--index", required=True)
    train.add_argument("--output-dir", required=True)
    train.add_argument("--config", default="configs/vocal_v1.json")
    train.add_argument("--epochs", type=int)
    train.add_argument("--device", default="auto")
    train.add_argument("--initial-checkpoint")

    evaluate = commands.add_parser("evaluate", help="evaluate a checkpoint")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--index", required=True)
    evaluate.add_argument("--split", choices=["train", "validation", "test"], default="test")
    evaluate.add_argument("--device", default="auto")

    subgroup = commands.add_parser(
        "evaluate-subgroups", help="report fixed-test metrics for male and female performers"
    )
    subgroup.add_argument("--checkpoint", required=True)
    subgroup.add_argument("--index", required=True)
    subgroup.add_argument("--output", required=True)
    subgroup.add_argument("--device", default="cpu")

    calibrate = commands.add_parser(
        "calibrate", help="select voicing/onset thresholds on the validation split"
    )
    calibrate.add_argument("--checkpoint", required=True)
    calibrate.add_argument("--index", required=True)
    calibrate.add_argument("--output", required=True)
    calibrate.add_argument("--device", default="auto")

    export = commands.add_parser("export", help="export a checkpoint for inference")
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--output", required=True)

    hybrid = commands.add_parser(
        "compare-hybrid", help="compare neural pitch with validation-calibrated YIN fusion"
    )
    hybrid.add_argument("--checkpoint", required=True)
    hybrid.add_argument("--index", required=True)
    hybrid.add_argument("--output", required=True)
    hybrid.add_argument("--device", default="cpu")

    pitch_benchmark = commands.add_parser(
        "benchmark-pitch", help="benchmark CREPE, RMVPE, PESTO, and FCPE"
    )
    pitch_benchmark.add_argument("--index", required=True)
    pitch_benchmark.add_argument("--output-dir", required=True)
    pitch_benchmark.add_argument("--rmvpe-checkpoint", required=True)
    pitch_benchmark.add_argument("--device", default="cpu")

    ensemble = commands.add_parser(
        "benchmark-pitch-voicing-ensemble",
        help="combine a new pitch model with a stable voicing model",
    )
    ensemble.add_argument("--pitch-checkpoint", required=True)
    ensemble.add_argument("--voicing-checkpoint", required=True)
    ensemble.add_argument("--index", required=True)
    ensemble.add_argument("--output", required=True)
    ensemble.add_argument("--output-checkpoint", required=True)
    ensemble.add_argument("--device", default="cpu")

    voicing_benchmark = commands.add_parser(
        "benchmark-voicing", help="calibrate and compare neural/YIN voicing gates"
    )
    voicing_benchmark.add_argument("--checkpoint", required=True)
    voicing_benchmark.add_argument("--index", required=True)
    voicing_benchmark.add_argument("--output", required=True)
    voicing_benchmark.add_argument("--output-checkpoint", required=True)
    voicing_benchmark.add_argument("--device", default="cpu")

    octave_fusion = commands.add_parser(
        "benchmark-octave-fusion",
        help="select conservative neural/YIN octave correction on validation",
    )
    octave_fusion.add_argument("--checkpoint", required=True)
    octave_fusion.add_argument("--index", required=True)
    octave_fusion.add_argument("--output", required=True)
    octave_fusion.add_argument("--output-checkpoint", required=True)
    octave_fusion.add_argument("--device", default="cpu")

    voicing_finetune = commands.add_parser(
        "fine-tune-voicing", help="fine-tune the voicing head with hard negatives"
    )
    voicing_finetune.add_argument("--checkpoint", required=True)
    voicing_finetune.add_argument("--index", required=True)
    voicing_finetune.add_argument("--output-dir", required=True)
    voicing_finetune.add_argument("--epochs", type=int, default=8)
    voicing_finetune.add_argument("--learning-rate", type=float, default=1e-3)
    voicing_finetune.add_argument("--negative-weight", type=float, default=3.0)
    voicing_finetune.add_argument("--hard-negative-weight", type=float, default=2.0)
    voicing_finetune.add_argument("--device", default="auto")

    voicing_refiner = commands.add_parser(
        "train-voicing-refiner",
        help="train an acoustic refiner from neural, YIN, and energy features",
    )
    voicing_refiner.add_argument("--checkpoint", required=True)
    voicing_refiner.add_argument("--index", required=True)
    voicing_refiner.add_argument("--output", required=True)
    voicing_refiner.add_argument("--epochs", type=int, default=20)
    voicing_refiner.add_argument("--learning-rate", type=float, default=2e-3)
    voicing_refiner.add_argument("--negative-weight", type=float, default=2.0)
    voicing_refiner.add_argument(
        "--objective",
        choices=("voicing", "overall"),
        default="voicing",
        help="optimize ordinary voicing labels or frames that contribute to overall accuracy",
    )
    voicing_refiner.add_argument("--device", default="auto")
    voicing_refiner.add_argument(
        "--wav-archive",
        help="local all_wav.zip used when normalized training WAV files were discarded",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "make-demo":
        manifest = create_demo_dataset(args.output_dir)
        print(json.dumps({"manifest": str(manifest)}, ensure_ascii=False))
        return 0
    if args.command == "import-humtrans":
        manifest = import_humtrans_subset(
            args.output_dir,
            train_per_performer=args.train_per_performer,
            eval_per_performer=args.eval_per_performer,
            seed=args.seed,
            corrected_label_dir=args.corrected_label_dir,
            correction_source_revision=args.correction_source_revision,
        )
        print(json.dumps({"manifest": str(manifest)}, ensure_ascii=False))
        return 0
    if args.command == "validate":
        report = validate_manifest(args.manifest)
        print(
            json.dumps(
                {
                    "entries": len(report.entries),
                    "splitCounts": report.split_counts,
                    "totalNotes": report.total_notes,
                },
                ensure_ascii=False,
            )
        )
        return 0
    if args.command == "prepare":
        config = TrainingConfig.load(args.config)
        index = prepare_dataset(args.manifest, args.output_dir, config)
        print(json.dumps({"index": str(index)}, ensure_ascii=False))
        return 0
    if args.command == "prepare-max-humtrans":
        config = TrainingConfig.load(args.config)
        index = prepare_max_humtrans_dataset(
            args.output_dir,
            args.corrected_label_dir,
            args.reference_index,
            config,
            max_train_per_performer=args.max_train_per_performer,
            workers=args.workers,
            seed=config.seed,
            include_evaluation_speakers=args.include_evaluation_speakers,
            retain_train_audio=not args.discard_train_audio,
            wav_archive=args.wav_archive,
        )
        print(json.dumps({"index": str(index)}, ensure_ascii=False))
        return 0
    if args.command == "prepare-gtsinger-low":
        config = TrainingConfig.load(args.config)
        keyword_args = {}
        if args.speaker:
            keyword_args["speakers"] = args.speaker
        index = prepare_gtsinger_low_dataset(
            args.output_dir,
            config,
            max_per_performer=args.max_per_performer,
            workers=args.workers,
            **keyword_args,
        )
        print(json.dumps({"index": str(index)}, ensure_ascii=False))
        return 0
    if args.command == "prepare-mir-qbsh-low":
        config = TrainingConfig.load(args.config)
        index = prepare_mir_qbsh_low_dataset(
            args.source_dir,
            args.output_dir,
            config,
            workers=args.workers,
            holdout_fraction=args.holdout_fraction,
            median_midi_min=args.median_midi_min,
            median_midi_max=args.median_midi_max,
            lower_decile_midi_max=args.lower_decile_midi_max,
            sampling_weight=args.sampling_weight,
        )
        print(json.dumps({"index": str(index)}, ensure_ascii=False))
        return 0
    if args.command == "prepare-mtg-qbsh-pseudo":
        config = TrainingConfig.load(args.config)
        index = prepare_mtg_qbsh_pseudo_dataset(
            args.source_dir,
            args.output_dir,
            args.checkpoint,
            config,
            device=args.device,
            median_midi_min=args.median_midi_min,
            median_midi_max=args.median_midi_max,
            holdout_fraction=args.holdout_fraction,
        )
        print(json.dumps({"index": str(index)}, ensure_ascii=False))
        return 0
    if args.command == "merge-indexes":
        index = merge_training_indexes(
            args.base_index, args.additional_index, args.output
        )
        print(json.dumps({"index": str(index)}, ensure_ascii=False))
        return 0
    if args.command == "train":
        config = TrainingConfig.load(args.config)
        if args.epochs is not None:
            config = replace(config, epochs=args.epochs)
        checkpoint = train_model(
            args.index,
            config,
            args.output_dir,
            args.device,
            initial_checkpoint=args.initial_checkpoint,
        )
        print(json.dumps({"checkpoint": str(checkpoint)}, ensure_ascii=False))
        return 0
    if args.command == "evaluate":
        metrics = evaluate_checkpoint(args.checkpoint, args.index, args.split, args.device)
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        return 0
    if args.command == "evaluate-subgroups":
        output = evaluate_gender_subgroups(
            args.checkpoint, args.index, args.output, args.device
        )
        print(json.dumps({"report": str(output)}, ensure_ascii=False))
        return 0
    if args.command == "calibrate":
        output, metrics = calibrate_checkpoint(
            args.checkpoint, args.index, args.output, args.device
        )
        print(
            json.dumps(
                {"checkpoint": str(output), "validation": metrics},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if args.command == "export":
        output = export_model(args.checkpoint, args.output)
        print(json.dumps({"model": str(output)}, ensure_ascii=False))
        return 0
    if args.command == "compare-hybrid":
        output = compare_neural_and_hybrid(
            args.checkpoint, args.index, args.output, args.device
        )
        print(json.dumps({"comparison": str(output)}, ensure_ascii=False))
        return 0
    if args.command == "benchmark-pitch":
        report = benchmark_pitch_estimators(
            args.index, args.output_dir, args.rmvpe_checkpoint, args.device
        )
        print(json.dumps({"report": str(report)}, ensure_ascii=False))
        return 0
    if args.command == "benchmark-pitch-voicing-ensemble":
        output = benchmark_pitch_voicing_ensemble(
            args.pitch_checkpoint,
            args.voicing_checkpoint,
            args.index,
            args.output,
            args.output_checkpoint,
            args.device,
        )
        print(json.dumps({"report": str(output)}, ensure_ascii=False))
        return 0
    if args.command == "benchmark-voicing":
        report = benchmark_voicing_gate(
            args.checkpoint,
            args.index,
            args.output,
            args.output_checkpoint,
            args.device,
        )
        print(json.dumps({"report": str(report)}, ensure_ascii=False))
        return 0
    if args.command == "benchmark-octave-fusion":
        report = benchmark_octave_fusion(
            args.checkpoint,
            args.index,
            args.output,
            args.output_checkpoint,
            args.device,
        )
        print(json.dumps({"report": str(report)}, ensure_ascii=False))
        return 0
    if args.command == "fine-tune-voicing":
        checkpoint = fine_tune_voicing_head(
            args.checkpoint,
            args.index,
            args.output_dir,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            negative_weight=args.negative_weight,
            hard_negative_weight=args.hard_negative_weight,
            requested_device=args.device,
        )
        print(json.dumps({"checkpoint": str(checkpoint)}, ensure_ascii=False))
        return 0
    if args.command == "train-voicing-refiner":
        checkpoint = train_voicing_refiner(
            args.checkpoint,
            args.index,
            args.output,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            negative_weight=args.negative_weight,
            objective=args.objective,
            requested_device=args.device,
            wav_archive=args.wav_archive,
        )
        print(json.dumps({"checkpoint": str(checkpoint)}, ensure_ascii=False))
        return 0
    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
