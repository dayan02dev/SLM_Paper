#!/usr/bin/env python3
"""Deidentify clinical text by removing all 18 HIPAA PHI types.

Usage:
    python scripts/deidentify_text.py --input data/raw/notes.txt --output data/processed/deidentified.txt
    python scripts/deidentify_text.py --input_dir data/raw/ --output_dir data/processed/
    echo "Patient John Doe SSN 123-45-6789" | python scripts/deidentify_text.py --stdin
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing.text_deidentifier import TextDeidentifier
from src.utils.logger import get_logger

logger = get_logger("deidentify")


def main():
    parser = argparse.ArgumentParser(description="Deidentify Clinical Text")
    parser.add_argument("--input", type=str, help="Input text file")
    parser.add_argument("--input_dir", type=str, help="Directory of text files")
    parser.add_argument("--output", type=str, help="Output file")
    parser.add_argument("--output_dir", type=str, help="Output directory")
    parser.add_argument("--stdin", action="store_true", help="Read from stdin")
    parser.add_argument("--strategy", type=str, default="token",
                        choices=["token", "redact", "synthetic"])
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    deidentifier = TextDeidentifier(
        replacement_strategy=args.strategy,
        use_ner=False,
    )

    if args.stdin:
        text = sys.stdin.read()
        result = deidentifier.deidentify(text)
        print(result.deidentified_text)
        if args.verbose:
            logger.info(f"Found {result.num_replacements} PHI entities: {result.phi_types_found}")
    elif args.input:
        text = Path(args.input).read_text()
        result = deidentifier.deidentify(text)
        output_path = args.output or args.input.replace(".txt", "_deidentified.txt")
        Path(output_path).write_text(result.deidentified_text)
        logger.info(f"Deidentified: {result.num_replacements} PHI entities removed")
        logger.info(f"Output: {output_path}")
    elif args.input_dir:
        input_dir = Path(args.input_dir)
        output_dir = Path(args.output_dir or str(input_dir) + "_deidentified")
        output_dir.mkdir(parents=True, exist_ok=True)

        total_phi = 0
        for txt_file in input_dir.glob("*.txt"):
            text = txt_file.read_text()
            result = deidentifier.deidentify(text)
            (output_dir / txt_file.name).write_text(result.deidentified_text)
            total_phi += result.num_replacements
            logger.info(f"  {txt_file.name}: {result.num_replacements} PHI entities")

        logger.info(f"Total: {total_phi} PHI entities removed across all files")
    else:
        parser.error("Provide --input, --input_dir, or --stdin")


if __name__ == "__main__":
    main()
