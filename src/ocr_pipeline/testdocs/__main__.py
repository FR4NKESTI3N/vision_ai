"""Write test documents and their truth: `python -m ocr_pipeline.testdocs --out
DIR`."""

import argparse
from pathlib import Path

from ocr_pipeline.testdocs.draw import write_images, write_pdf
from ocr_pipeline.testdocs.truth import DocSpec, truth_document


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m ocr_pipeline.testdocs", description=__doc__
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="folder to write to"
    )
    parser.add_argument(
        "--count", type=int, default=1, help="number of documents"
    )
    parser.add_argument(
        "--pages", type=int, default=20, help="pages per document"
    )
    parser.add_argument(
        "--seed", type=int, default=1, help="seed of the first document"
    )
    form = parser.add_mutually_exclusive_group()
    form.add_argument(
        "--images",
        action="store_true",
        help="a folder of PNGs instead of a PDF",
    )
    form.add_argument(
        "--heavy", action="store_true", help="PDFs of about 1 MB per page"
    )
    args = parser.parse_args()
    if args.count < 1 or args.pages < 1 or args.seed < 0:
        parser.error(
            "--count and --pages must be at least 1, --seed at least 0"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    for seed in range(args.seed, args.seed + args.count):
        spec = DocSpec(seed, args.pages, heavy=args.heavy)
        if args.images:
            folder = args.out / spec.stem
            folder.mkdir(exist_ok=True)
            write_images(spec, folder)
        else:
            write_pdf(spec, args.out / spec.file_name)
        truth = truth_document(spec).model_dump_json(indent=1)
        (args.out / f"{spec.stem}.json").write_text(truth, encoding="utf-8")


if __name__ == "__main__":
    main()
