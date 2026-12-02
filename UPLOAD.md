# Upload to GitHub

This directory is the complete repository root. It contains the code, sixteen Excel
workbooks, documentation, licenses, tests and integrity checks.

## Browser upload

1. Extract the ZIP and open `nature-cities-bipv`.
2. Open the target repository and select **Add file > Upload files**.
3. Upload every file and subdirectory inside `nature-cities-bipv`. The repository
   root should directly contain `README.md`, `scripts/`, `data/` and the other items.
4. Verify that all **56 files** are included. In particular, check `.gitignore` and
   `.gitattributes`, which may be omitted from a drag-and-drop selection. Add them
   separately if needed.
5. Commit the files, then download or clone the repository and run
   `python verify_repository.py` to verify its contents.

Uploading only the ZIP stores an archive; it does not expand the repository contents.
The ZIP can optionally be attached to a release after the repository is created.
See the [GitHub upload documentation](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository).

## Included preparation

- All ten scripts from both source archives are retained. The two unrelated
  `get.py` scripts have distinct descriptive names.
- Both missing module-area divisions have been corrected and tested.
- All workbooks are under `data/workbooks/`; bundled analysis paths are synchronized.
- Filenames, documentation, code comments, messages and workbook text use English.
  Numeric observations, calculation rules, cached results and workbook layouts are
  preserved. Text references in formulas and code follow the English names.
- Code uses the MIT license. Third-party records and workbook data have separate
  rights information.

## Scope

This package does not supply missing building GeoJSON, weather files, trained models
or complete production configurations. Packaging also does not establish third-party
redistribution rights. See `README.md`, `docs/REPRODUCIBILITY.md` and `data/RIGHTS.md`.
