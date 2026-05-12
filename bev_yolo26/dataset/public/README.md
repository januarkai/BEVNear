# Public Datasets

Place extracted public datasets here.

Recommended roots:

- `dataset/public/bdd100k/`
- `dataset/public/bdd100k_kaggle/`
- `dataset/public/culane/`

The project default uses `BDD100K` for the active Track 1 tasks:

- vehicle detection
- drivable-area segmentation
- lane-line segmentation

## BDD100K bootstrap

Put the official BDD100K archives in `dataset/public/bdd100k/downloads/`.

The bootstrap script does not depend on archive filenames. It recognizes the official packages by MD5 checksum and extracts them into the configured layout.

Expected BDD100K package checksums:

- `5a0359c86a0b8713adab1eee9a3041cb` for the 100K image archive
- `b86a3e1b7edbcad421b7dad2b3987c94` for detection annotations
- `0abc320461200b1d7916f82fdcd64a96` for drivable-area masks
- `dfe74f9ed6800765a0047414d620a186` for lane-marking masks

Use the bootstrap checker before building manifests:

```bash
.venv/bin/python src/prepare_public_data.py --check-only --extract-archives
```

Use the checksum verifier when you want a downloads-only gate before extraction:

```bash
.venv/bin/python src/check_bdd100k_archives.py --strict
```

Then build manifests after the archives are unpacked:

```bash
.venv/bin/python src/prepare_public_data.py --extract-archives
```

## Kaggle BDD100K repack

If you are using the Kaggle repack `solesensei/solesensei_bdd100k`, extract it under `dataset/public/bdd100k_kaggle/` and use `config/datasets/kaggle_bdd100k_multitask.yaml`.

That config accepts multiple candidate paths for the older `bdd100k_labels_release` and `bdd100k_seg` layouts, so it can fit common Kaggle repacks without changing the default official-data workflow.

Start with:

```bash
.venv/bin/python src/prepare_public_data.py --check-only --dataset config/datasets/kaggle_bdd100k_multitask.yaml
```

If you enable `CULane` in `config/datasets/public_multitask.yaml`, the manifest builder will append lane-only records from that dataset as additional supervision.
