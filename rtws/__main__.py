import argparse
import sys
from .pipeline import run_pipeline




def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Arabic words in the console report
    parser = argparse.ArgumentParser(description="Real-Time AR Word Search Solver")
    parser.add_argument("--source", default="0", help="Camera index (0, 1, ...), video path, or image folder")
    parser.add_argument("--words", default="words.txt", help="Path to target words text file")
    parser.add_argument("--mirror", action="store_true", help="Flip webcam frame horizontally")
    parser.add_argument("--width", type=int, default=1280, help="Capture frame width")
    parser.add_argument("--height", type=int, default=720, help="Capture frame height")
    parser.add_argument("--freepath", action="store_true", help="B2: Enable free-path  bent word search")
    parser.add_argument("--lang", default="auto", choices=["auto", "en", "ar"], help="B1: grid language (auto = Arabic if the words file has Arabic letters)")

    args = parser.parse_args()

    run_pipeline(
        source=int(args.source) if args.source.isdigit() else args.source,
        words_file=args.words,
        mirror=args.mirror,
        width=args.width,
        height=args.height,
        free_path=args.freepath,
        lang=args.lang,
    )


if __name__ == "__main__":
    main()