from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"

EXCLUDE_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
}

EXCLUDE_RUNTIME_PATHS = {
    ("data", "projects"),
    ("data", "uploads"),
    ("outputs",),
}

PLATFORMS = {
    "windows": {
        "folder": "SearchSpaceDiagnosticsStudio-v1.0.0-Windows",
        "source": ROOT / "platform_packages" / "SearchSpaceDiagnosticsStudio-v1.0.0-Windows",
        "files": ["README_WINDOWS.md", "install_windows.ps1", "start_windows.bat", "start_windows.ps1"],
    },
    "macos": {
        "folder": "SearchSpaceDiagnosticsStudio-v1.0.0-macOS",
        "source": ROOT / "platform_packages" / "SearchSpaceDiagnosticsStudio-v1.0.0-macOS",
        "files": ["README_MACOS.md", "install_macos.sh", "start_macos.command"],
    },
    "linux": {
        "folder": "SearchSpaceDiagnosticsStudio-v1.0.0-Linux",
        "source": ROOT / "platform_packages" / "SearchSpaceDiagnosticsStudio-v1.0.0-Linux",
        "files": ["README_LINUX.md", "install_linux.sh", "start_linux.sh"],
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Create clean platform release folders and zip archives.")
    parser.add_argument("--version", default="v1.0.0", help="Release version label, default v1.0.0.")
    args = parser.parse_args()
    DIST.mkdir(exist_ok=True)
    for platform, config in PLATFORMS.items():
        folder = config["folder"].replace("v1.0.0", args.version)
        target = DIST / folder
        if target.exists():
            shutil.rmtree(target)
        copy_source_tree(target)
        overlay_platform_files(config, target)
        archive = DIST / f"{folder}.zip"
        if archive.exists():
            archive.unlink()
        zip_dir(target, archive)
        print(f"Created {target}")
        print(f"Created {archive}")
    return 0


def copy_source_tree(target: Path) -> None:
    def ignore(dir_path: str, names: list[str]) -> set[str]:
        current = Path(dir_path).resolve()
        ignored: set[str] = set()
        for name in names:
            path = current / name
            rel = path.relative_to(ROOT).parts if path.is_relative_to(ROOT) else ()
            if name in EXCLUDE_DIRS:
                ignored.add(name)
            elif rel in EXCLUDE_RUNTIME_PATHS:
                ignored.add(name)
            elif name.endswith((".pyc", ".pyo", ".log")):
                ignored.add(name)
        return ignored

    shutil.copytree(ROOT, target, ignore=ignore)
    ensure_runtime_placeholders(target)


def ensure_runtime_placeholders(target: Path) -> None:
    for relative in ["data/projects", "data/uploads", "outputs", "logs"]:
        directory = target / relative
        directory.mkdir(parents=True, exist_ok=True)
        (directory / ".gitkeep").write_text("", encoding="utf-8")


def overlay_platform_files(config: dict[str, object], target: Path) -> None:
    source = Path(config["source"])
    for filename in config["files"]:
        shutil.copy2(source / filename, target / filename)


def zip_dir(source: Path, archive: Path) -> None:
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in source.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(source.parent))


if __name__ == "__main__":
    raise SystemExit(main())
