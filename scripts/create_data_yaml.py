import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Create a YOLO data.yaml for prepared RDD2022 output")
    parser.add_argument("prepared_dataset", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dataset = args.prepared_dataset.resolve()
    output = args.output.resolve() if args.output else dataset / "data.yaml"
    output.write_text(
        "\n".join([
            "train: images/train",
            "val: images/val",
            "test: images/test",
            "names:",
            "  0: pothole",
            "",
        ]),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
