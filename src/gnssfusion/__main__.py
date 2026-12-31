"""`python -m gnssfusion` reproduces every number and figure in the README."""
import argparse

from . import report
from .dataset import download
from .evaluate import evaluate_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/ppc", help="dataset folder")
    parser.add_argument("--cache", default="data/cache", help="GNSS solutions")
    parser.add_argument("--out", default="results", help="tables and figures")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    root = download(args.data)
    results = evaluate_all(root, args.cache, workers=args.workers)
    report.write(results, args.out)
    print(report.markdown(results))


if __name__ == "__main__":
    main()
