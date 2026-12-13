"""Generate a portable dashboard and log two local MLflow runs."""

import argparse
import json
import webbrowser
from pathlib import Path

from .tracking import history, log
from .train import train


def write(result, folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    static = Path(__file__).parent / "static"

    def read(name):
        return (static / name).read_text(encoding="utf-8")

    page = (
        read("index.html")
        .replace("/*STYLE*/", read("style.css"))
        .replace("/*APP*/", read("main.js"))
    )
    data = json.dumps(result, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    target = folder / "pulse.html"
    target.write_text(page.replace("/*DATA*/", data), encoding="utf-8")
    metrics = {k: v for k, v in result.items() if k != "events"}
    (folder / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8"
    )
    return target.resolve()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("output"))
    args = parser.parse_args()
    if args.history:
        history(args.out)
        return
    if not 0 <= args.seed < 2**32:
        parser.error("Use a seed between 0 and 4294967295")
    print("Training and computing local SHAP values...", flush=True)
    result = train(args.seed)
    result["runs"] = log(result, args.out)
    path = write(result, args.out)
    print(path)
    if args.open:
        webbrowser.open(path.as_uri())


if __name__ == "__main__":
    main()
