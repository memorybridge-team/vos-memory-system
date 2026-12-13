import argparse
from pathlib import Path
import sys
import unittest

from .common import ROOT, environment
from .data import load_config


def parser():
    p = argparse.ArgumentParser(description="CPU streaming OLS/Ridge for Small → Base+ state pairs")
    commands = p.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="accumulate fit/dev statistics, then select/export affine maps")
    fit.add_argument("--config", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--resume", action="store_true")
    fit.add_argument("--smoke-videos", type=int, help="deterministic subset per split; marked smoke")
    fit.add_argument("--seed", type=int, default=7)
    sel = commands.add_parser("select", help="new alpha sweep using saved stats; does not read pairs")
    sel.add_argument("--run", type=Path, required=True)
    sel.add_argument("--output", type=Path, required=True)
    sel.add_argument("--alphas", type=float, nargs="+")
    ev = commands.add_parser("evaluate", help="evaluate actual FP64/FP32/BF16 outputs")
    ev.add_argument("--selection", type=Path, required=True)
    ev.add_argument("--split", choices=("fit", "development", "both"), default="both")
    ev.add_argument("--adamw-dir", type=Path)
    ev.add_argument("--output", type=Path)
    ev.add_argument("--resume", action="store_true")
    aw = commands.add_parser("train-adamw", help="same observations, original 30-epoch AdamW recipe")
    aw.add_argument("--run", type=Path, required=True)
    aw.add_argument("--output", type=Path, required=True)
    aw.add_argument("--epochs", type=int, help="override only for a smoke dataset")
    aw.add_argument("--resume", action="store_true")
    diag = commands.add_parser("diagnose", help="direct/streaming/explicit-gradient solve checks on actual pairs")
    diag.add_argument("--config", type=Path, required=True)
    diag.add_argument("--output", type=Path, required=True)
    commands.add_parser("test", help="run local unit/integration tests")
    commands.add_parser("environment", help="print the actual Python/PyTorch CPU runtime")
    commands.add_parser("campaign", help="preflight, sequential experiment execution and status")
    return p


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "campaign":
        from .campaign import main as campaign_main
        return campaign_main(argv[1:])
    args = parser().parse_args(argv)
    try:
        if args.command == "fit":
            from .pipeline import fit, select, load_selection
            cfg = load_config(args.config)
            run = fit(cfg, args.output, resume=args.resume, smoke_videos=args.smoke_videos, seed=args.seed)
            selected = run / "selection"
            if (selected / "selection.json").exists() and args.resume:
                load_selection(selected)
                print(f"completed selection already exists: {selected}")
            else:
                select(run, selected)
        elif args.command == "select":
            from .pipeline import select
            select(args.run, args.output, args.alphas)
        elif args.command == "evaluate":
            from .evaluation import evaluate
            evaluate(args.selection, split=args.split, adamw_dir=args.adamw_dir, output=args.output, resume=args.resume)
        elif args.command == "train-adamw":
            from .adamw import train
            train(args.run, args.output, epochs=args.epochs, resume=args.resume)
        elif args.command == "diagnose":
            from .diagnostics import diagnose
            diagnose(load_config(args.config), args.output)
        elif args.command == "test":
            suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
            result = unittest.TextTestRunner(verbosity=2).run(suite)
            if not result.wasSuccessful():
                raise SystemExit(1)
        else:
            import json
            print(json.dumps(environment(), indent=2))
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
