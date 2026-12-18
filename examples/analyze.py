"""Ask RADAR a question about a local data directory."""
import argparse
import json
import sys

from data_analysis import RADAR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("question")
    parser.add_argument("--model")
    parser.add_argument("--output-dir", default="radar_outputs")
    progress = parser.add_mutually_exclusive_group()
    progress.add_argument("--quiet", dest="verbose", action="store_false", help="Hide progress")
    progress.add_argument("--verbose", action="store_true", help="Show progress even in logs")
    parser.set_defaults(verbose=sys.stderr.isatty())
    args = parser.parse_args()
    try:
        agent = RADAR(model=args.model, output_dir=args.output_dir, verbose=args.verbose)
        agent.process_dataset(args.dataset)
        result = agent.query(args.question)
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error
    if result.error:
        raise SystemExit(result.error)
    print(json.dumps(result.answer, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
