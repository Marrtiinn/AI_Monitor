"""Command line: python main.py call.txt | python main.py --audio call.mp3"""
import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from qa.config import ConfigError, load_config
from qa.gemini import GeminiAuditor
from qa.offline import analyze_offline
from qa.report import format_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit one sales call and print the report.")
    parser.add_argument("file", help="UTF-8 transcript, or a recording with --audio")
    parser.add_argument("--audio", action="store_true")
    parser.add_argument("--offline", action="store_true", help="keyword matching, no API call")
    args = parser.parse_args()
    if args.audio and args.offline:
        parser.error("--audio needs Gemini")

    load_dotenv()
    try:
        config = load_config()
    except ConfigError as error:
        sys.exit(str(error))
    if config.is_example:
        print("Warning: using the fictional example config.", file=sys.stderr)

    if args.offline:
        report = analyze_offline(config, Path(args.file).read_text("utf-8"))
    else:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            sys.exit("GEMINI_API_KEY is not set. Use --offline to run without it.")
        auditor = GeminiAuditor(config, api_key)
        if args.audio:
            report = auditor.analyze(audio_path=args.file)
        else:
            report = auditor.analyze(transcript=Path(args.file).read_text("utf-8"))
    print(format_report(report))


if __name__ == "__main__":
    main()
