"""Download and extract solesensei/solesensei_bdd100k from Kaggle.

Usage:
    .venv/bin/python src/download_kaggle_bdd100k.py [--dest DEST] [--skip-download] [--skip-verify]

Authentication (one of):
  - Place ~/.kaggle/kaggle.json  ({"username": "...", "key": "..."})
  - Set env vars KAGGLE_USERNAME and KAGGLE_KEY

After extraction the script runs prepare_public_data.py --check-only to confirm
the layout matches config/datasets/kaggle_bdd100k_multitask.yaml.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_SLUG = "solesensei/solesensei_bdd100k"
DEFAULT_DEST = PROJECT_ROOT / "dataset" / "public" / "bdd100k_kaggle"
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "datasets" / "kaggle_bdd100k_multitask.yaml"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _python() -> str:
    """Return the current interpreter so venv is preserved."""
    return sys.executable


def _ensure_kaggle() -> None:
    """Install the kaggle package into the active venv if it is missing."""
    try:
        import kaggle  # noqa: F401
        return
    except ImportError:
        pass
    except ValueError:
        # kaggle is installed but triggers auth at import time; credentials are
        # checked separately in _check_auth() — treat this as "package present".
        return

    print("[download] kaggle package not found – installing …")
    subprocess.check_call(
        [_python(), "-m", "pip", "install", "--quiet", "kaggle"],
        stdout=sys.stdout,
        stderr=sys.stderr,
    )
    # Reload sys.path so the freshly installed package is importable.
    import importlib
    import site
    importlib.invalidate_caches()
    for path in site.getsitepackages():
        if path not in sys.path:
            sys.path.insert(0, path)


def _check_auth() -> None:
    """Abort early with a helpful message if Kaggle credentials are absent or incomplete."""
    import json as _json

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    has_env = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))

    if has_env:
        print("[download] Credentials: env vars KAGGLE_USERNAME / KAGGLE_KEY")
        return

    if kaggle_json.exists():
        # Validate the file contains both required fields.
        try:
            creds = _json.loads(kaggle_json.read_text())
        except Exception as exc:
            print(
                f"\n[error] {kaggle_json} is not valid JSON: {exc}\n"
                "Re-download it from https://www.kaggle.com/settings → API → Create New Token\n",
                file=sys.stderr,
            )
            sys.exit(1)

        missing = [k for k in ("username", "key") if not creds.get(k)]
        if missing:
            print(
                f"\n[error] {kaggle_json} is missing field(s): {', '.join(missing)}\n"
                "Re-download it from https://www.kaggle.com/settings → API → Create New Token\n",
                file=sys.stderr,
            )
            sys.exit(1)

        # Ensure permissions are not too open (Kaggle CLI requires 600).
        kaggle_json.chmod(0o600)
        print(f"[download] Credentials: {kaggle_json}  (username={creds['username']})")
        return

    print(
        "\n[error] Kaggle credentials not found.\n"
        "Set them up with ONE of these methods:\n\n"
        "  1. Create ~/.kaggle/kaggle.json:\n"
        '     {"username": "YOUR_USERNAME", "key": "YOUR_API_KEY"}\n'
        "     chmod 600 ~/.kaggle/kaggle.json\n\n"
        "  2. Export env vars before running this script:\n"
        "     export KAGGLE_USERNAME=YOUR_USERNAME\n"
        "     export KAGGLE_KEY=YOUR_API_KEY\n\n"
        "Get your API key from https://www.kaggle.com/settings → API → Create New Token\n",
        file=sys.stderr,
    )
    sys.exit(1)


def _download(dest: Path) -> Path:
    """Download the dataset zip into *dest* using the Kaggle CLI."""
    dest.mkdir(parents=True, exist_ok=True)

    # kaggle datasets download writes <dataset-name>.zip in the cwd / --path.
    zip_name = DATASET_SLUG.split("/")[1] + ".zip"
    zip_path = dest / zip_name

    if zip_path.exists():
        print(f"[download] Archive already present: {zip_path}  (skipping download)")
        return zip_path

    print(f"[download] Downloading {DATASET_SLUG} → {dest} …")
    print("[download] This is ~9.9 GB and may take several minutes.\n")

    # Use the kaggle CLI binary installed alongside the package.
    kaggle_bin = Path(_python()).parent / "kaggle"
    cmd = [
        str(kaggle_bin),
        "datasets", "download",
        "-d", DATASET_SLUG,
        "--path", str(dest),
    ]
    result = subprocess.run(cmd, stdout=sys.stdout, stderr=sys.stderr)
    if result.returncode != 0:
        print("[error] kaggle download failed.", file=sys.stderr)
        sys.exit(result.returncode)

    if not zip_path.exists():
        # Kaggle CLI sometimes names the file differently; find any zip.
        zips = list(dest.glob("*.zip"))
        if not zips:
            print("[error] No .zip file found after download.", file=sys.stderr)
            sys.exit(1)
        zip_path = zips[0]

    print(f"[download] Archive saved: {zip_path}")
    return zip_path


def _extract(zip_path: Path, dest: Path) -> None:
    """Extract *zip_path* into *dest*, skipping files that already exist."""
    print(f"\n[extract] Extracting {zip_path.name} → {dest} …")

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        total = len(members)
        extracted = 0
        skipped = 0

        for member in members:
            target = dest / member.filename
            if target.exists() and not member.is_dir():
                skipped += 1
                continue
            zf.extract(member, dest)
            extracted += 1
            if extracted % 5000 == 0:
                print(f"[extract]   {extracted}/{total} files …")

    print(f"[extract] Done – extracted {extracted}, skipped {skipped} existing files.")


def _verify(config: Path) -> int:
    """Run prepare_public_data.py --check-only and return its exit code."""
    print(f"\n[verify] Running dataset check with {config.name} …")
    result = subprocess.run(
        [_python(), str(PROJECT_ROOT / "src" / "prepare_public_data.py"),
         "--check-only", "--dataset", str(config)],
        stdout=sys.stdout,
        stderr=sys.stderr,
    )
    return result.returncode


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and extract solesensei/solesensei_bdd100k from Kaggle.",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=DEFAULT_DEST,
        help=f"Extraction target directory. Default: {DEFAULT_DEST}",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Dataset config to use for post-extraction verification.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip the Kaggle download step (use an already-present zip).",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Skip extraction (assume files are already in place).",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip the post-extraction dataset check.",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep the downloaded zip after extraction (default: delete it).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dest: Path = args.dest.resolve()
    config: Path = args.config.resolve()

    print(f"[download] Dataset  : {DATASET_SLUG}")
    print(f"[download] Dest     : {dest}")
    print(f"[download] Config   : {config}\n")

    # ── 1. Kaggle package ────────────────────────────────────────────────────
    if not args.skip_download:
        _ensure_kaggle()
        _check_auth()

    # ── 2. Download ──────────────────────────────────────────────────────────
    zip_path: Path | None = None
    if not args.skip_download:
        zip_path = _download(dest)
    else:
        # Try to locate an existing zip in dest.
        zips = list(dest.glob("*.zip"))
        if zips:
            zip_path = zips[0]
            print(f"[download] Skipped – using existing archive: {zip_path}")
        else:
            print("[download] Skipped – no zip found (assuming files already extracted).")

    # ── 3. Extract ───────────────────────────────────────────────────────────
    if not args.skip_extract:
        if zip_path and zip_path.exists():
            _extract(zip_path, dest)
            if not args.keep_zip:
                print(f"[extract] Removing archive {zip_path.name} …")
                zip_path.unlink()
        else:
            print("[extract] No zip to extract – skipping.")
    else:
        print("[extract] Skipped.")

    # ── 4. Verify ────────────────────────────────────────────────────────────
    if not args.skip_verify:
        rc = _verify(config)
        if rc != 0:
            print(
                "\n[verify] Check reported issues. Review the output above.\n"
                "If paths differ from the expected layout, edit:\n"
                f"  {config}\n",
                file=sys.stderr,
            )
            sys.exit(rc)
        print("\n[verify] Dataset layout looks good.")
    else:
        print("[verify] Skipped.")

    print(
        "\n[done] Next steps:\n"
        f"  .venv/bin/python src/prepare_public_data.py --dataset {args.config}\n"
        f"  .venv/bin/python src/validate_dataset.py    --dataset {args.config}\n"
        f"  .venv/bin/python src/train.py               --dataset {args.config} --dry-run\n"
    )


if __name__ == "__main__":
    main()
