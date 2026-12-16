import argparse
from .main import run_pipeline


def main():
    p = argparse.ArgumentParser(description="Real-Time AR Word Search Solver")
    p.add_argument("--source", default="0", help="Camera index (0, 1...), video path, or image folder")
    p.add_argument("--words", default="words.txt", help="Path to target words text file")
    p.add_argument("--mirror", action="store_true", help="Flip webcam horizontally before processing")
    args = p.parse_args()

    src = int(args.source) if args.source.isdigit() else args.source
    run_pipeline(source=src, words_file=args.words, mirror=args.mirror)


if __name__ == "__main__":
    main()