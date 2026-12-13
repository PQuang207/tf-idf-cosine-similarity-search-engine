from dataclasses import dataclass, field
from pathlib import Path
import sys


@dataclass
class Document:
    id: int = -1
    filename: str = ""
    content: str = ""
    termCount: dict[str, int] = field(default_factory=dict)
    tokenCount: int = 0
    weights: dict[str, float] = field(default_factory=dict)
    norm: float = 0.0


@dataclass
class RawFile:
    filename: str = ""
    content: str = ""


def readAllTxtFiles(folderPath: str) -> list[RawFile]:
    folder = Path(folderPath)
    if not folder.exists() or not folder.is_dir():  # Kiem tra ton tai duong dan va co phai thu muc khong
        raise RuntimeError(f"Loi: Thu muc '{folderPath}' khong ton tai!")

    filePaths: list[Path] = []
    for entry in folder.iterdir():
        if entry.is_file() and entry.suffix == ".txt":  # Kiem tra co phai file va la file co duoi .txt
            filePaths.append(entry)

    filePaths.sort(key=lambda p: p.name)

    rawFiles: list[RawFile] = []
    for path in filePaths:
        try:
            with open(path, "r", encoding="utf-8") as inFile:
                content = inFile.read()
        except OSError:
            print(f"[Canh bao] Khong mo duoc file: {path.name} -> Bo qua.", file=sys.stderr)
            continue
        rawFiles.append(RawFile(filename=path.name, content=content))
    return rawFiles


def Chao() -> None:
    print("Hello world! 123", end="")