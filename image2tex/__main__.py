"""Command-line interface for Image2Tex."""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train", help="Train or fine-tune on paired images and LaTeX")
    commands.add_parser("predict", help="Recognize LaTeX from one or more images")
    arguments = sys.argv[1:]
    command = parser.parse_args(arguments[:1]).command
    if command == "train":
        from .train import main as run
    else:
        from .inference import main as run
    run(arguments[1:], prog=f"{parser.prog} {command}")


if __name__ == "__main__":
    main()
