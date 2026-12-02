# City-scale BIPV analysis workbooks

This package contains the 16 Excel workbooks from the author-selected analysis
archive, with 69 worksheets. They include geometry/generation summaries, economic
inputs and results, carbon calculations, local rooftop summaries and sampled grids.
These are analysis tables, not the raw building GeoJSON, EPW weather files or full
Radiance outputs.

Workbook filenames, sheet names, column labels and notes have been translated into
English. Numeric values, cached formula results, calculation rules and layouts are
preserved. Formula text references follow translated labels where needed. The two
main `LCOE_Wide` sheets and `Generation_Corrected` contain 1,090 non-empty city records;
worksheet dimensions can include additional empty/formatted rows.

## Files and navigation

- `workbooks/`: English-language XLSX files.
- [FILE_GUIDE.md](FILE_GUIDE.md): English overview of each workbook.
- `metadata/worksheets.csv`: sheet names, populated-row counts and worksheet dimensions.
- `metadata/columns.csv`: exact first-row cell text indexed by workbook/sheet/column.
  Some presentation sheets begin with a title rather than a table header; this
  inventory deliberately does not invent variable definitions for those cells.
- `metadata/source_urls.csv`: source URLs found in cell text, with workbook, sheet
  and cell locations. These are preserved provenance links, not a new verification
  of their accessibility, licensing or evidential quality.
- `metadata/files.csv`: file sizes and SHA-256 checksums.
- `SHA256SUMS.txt`: checksums for this data package.

Read the existing `Assumptions`, `Calculation_Notes`, `Sources`, `Sources_Assumptions` and
alignment sheets for definitions, equations and recorded provenance. Row keys and
field labels vary between workbooks. Do not join by city name alone: use the recorded
generation-order identifier where available and verify country/region/model identity.
Grid tables contain multiple records per city by design.

## Units and missing values

Column suffixes specify units, including m2, kWh, GWh, TWh, USD/kWh and gCO2e/kWh.
Unit conversion follows 1 GWh = 10^6 kWh and 1 TWh = 10^9 kWh. A ratio to electricity
tariff is dimensionless. A proportion stored as a fraction is not automatically a
percentage; consult the relevant header and workbook explanation before conversion.
Empty cells remain empty and must not automatically be treated as zeros. Identifier formats are preserved; translated text flags retain their original meaning.

## Inspection

From the repository root, Python users can inspect the files without modifying them:

```sh
python -m pip install openpyxl
python data/verify_checksums.py
```

Use `openpyxl.load_workbook(path, read_only=True, data_only=True)` to read cached
results, or `data_only=False` to inspect formulas. Excel may recalculate when a file
is opened and saved, which changes the distributed bytes and may change formula
caches; keep a copy of the deposited files for provenance checks.

The packaging audit found no Excel error-typed cells and found cached values for
23,777 formula cells. This is a structural check, not a validation of every formula
or a certification that every historical summary matches the submitted manuscript.
The code's new area correction was not applied to these workbooks again.

## Rights and citation

See [RIGHTS.md](RIGHTS.md). The repository's MIT software license does not extend to
these workbooks or third-party records. No blanket data license is assigned by this
package. Source URLs alone do not establish permission to redistribute.

Citation guidance is in [CITATION.md](../CITATION.md). No published-article status or
DOI is asserted here.
