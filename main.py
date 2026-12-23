import argparse
from pathlib import Path

from src.data import prepare
from src.train import train_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--archive", type=Path, default=Path("news.tsv.gz"))
    args = parser.parse_args()

    (args.run / "final").mkdir(parents=True)
    prepare(args.archive, args.run)
    train_all(args.run)


if __name__ == "__main__":
    main()
