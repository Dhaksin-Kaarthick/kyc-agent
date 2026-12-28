"""Download the pinned models and model program into data/, checking every checksum."""

import zipfile
from pathlib import PurePosixPath

from common import ROOT, load_yaml

from kyc.ingestion.opensanctions_pairs import download_snapshot


def main() -> None:
    config = load_yaml("llm.yaml")
    for model in config["models"].values():
        download_snapshot(model["url"], model["sha256"], ROOT / config["model_dir"] / model["file"])
        print(f"verified {model['file']}")
    folder = (ROOT / config["executable"]).parent
    for part in config["program"]:
        name = part["url"].rsplit("/", 1)[1]
        path = download_snapshot(part["url"], part["sha256"], folder.parent / "zips" / name)
        with zipfile.ZipFile(path) as archive:
            for entry in archive.namelist():
                if PurePosixPath(entry).is_absolute() or ".." in entry or ":" in entry:
                    raise SystemExit(f"unsafe entry name in {name}: {entry}")
                if not (folder / entry).exists():
                    archive.extract(entry, folder)
        print(f"verified {name}")


if __name__ == "__main__":
    main()
