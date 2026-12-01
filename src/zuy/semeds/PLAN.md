# Plan: support the current SEM-EDS export

Status: partially implemented; the workbook and site-path changes remain uncommitted.

## Evidence and scope

The inspected batch is `201126`, especially `2725v1/Site 1`. It contains
21 pairs of files: `1.Txt` through `21.Txt` are UTF-8 EMSA/MAS XY spectra;
`1(1).txt` through `21(1).txt` are acquisition notes, not spectra. Each
inspected spectrum has 2,048 energy/count pairs from -0.20 to 20.27 keV,
with 0.01 keV spacing. The spectrum header declares `SIGNALTYPE: EDS`.
The files contain Unicode line labels and CRLF line endings. There is also a
TIFF image. Another sample has a `Beam Measurement 2.Txt` spectrum and a
matching notes file, so a leading-digit filename is not a reliable format
test. Whether beam measurements should be included in sample plots needs a
user decision; do not silently discard or merge them.

The new spectrum is structurally similar to the existing `src/zuy/data/1.msa`:
this evidence does not establish a new numeric spectrum format. The existing
`parse_msa_file` can read the observed XY layout. The current converter uses a
case-sensitive `*.txt` glob and therefore misses `.Txt` on Linux, while it
would treat the numbered notes as spectra, write invalid `.msa` files, and
rename the notes to `.bak`. Its broad substitution can also alter unrelated
header values. It does not validate before renaming the original.

The sample/site nesting affects output naming: plots are named `Site 1`, and
the optional copy operation identifies a sample only from the file or immediate
parent name, so it cannot route these spectra and plots. Multiple sites would
also collide if named only by sample. Image conversion flattens names into
`processed`, and `main` attempts it before creating that directory; repeated
image stems could collide. These are integration issues, not proof that the
image format changed.

The batch root has `201126.xlsx`, with a `Label` header, element columns,
`Total`, and three `Project Path` columns, matching the existing reader's
expected shape. Existing processed outputs are present, but may be cached; they
do not prove a fresh run works. No spreadsheet format change is established
from this example. Preserve the existing spreadsheet behavior and verify it
with fresh outputs. The example folder itself has no XLSX: the full pipeline
currently requires the batch root, not just `Site 1`.

### Workbook row accounting

The workbook reader reads only the first worksheet, finds headers by matching
`Label` in the first column, and treats nonblank rows after each header as a
table. Numeric rows before the first recognized header are silently omitted;
additional worksheets are not examined. If no header is recognized, an
unhelpful `IndexError` currently occurs. The `O` column alone determines whether
a table is classified as weight data, and the main pipeline uses only weight
data. Cleaning derives sample identity using the first row's separator, coerces
invalid spot labels to missing values, and can leave missing sample identifiers.
Grouping drops rows with missing grouping keys by default. Numeric conversion in
`df_split` can also silently replace nonnumeric cells with missing values.
Existing `processed` workbooks can be reused without rereading the source.
Logging table sizes is not an end-to-end reconciliation.

For `201126.xlsx`, a fresh read of the first and only worksheet found one header
on Excel row 3 and 112 following nonblank numeric-label rows. The current
merge, clean and split stages each retained 112 rows, with seven samples and no
missing or duplicate `(Zakazka, Sample, No)` indices. This confirms row counts
for this file, not the correctness of every value or other workbooks.

## Proposed implementation steps

1. **Capture compatibility and identification.** Add small representative,
   non-sensitive fixtures or synthetic files modeled on the observed export,
   plus existing-format regression coverage. Identify spectra by a
   case-insensitive text extension and EMSA/MAS content, not filename alone;
   distinguish notes, unrelated text, malformed spectrum candidates and
   non-numbered spectra. Confirm the desired treatment of beam measurements
   before defining their inclusion in plots. Include mixed-case extensions,
   CRLF and Unicode labels in tests.
2. **Convert safely.** Update `pipelines/convert_spectra.py` to validate the
   observed XY data and required metadata before producing `.msa`. Preserve
   the original acquisition files, numeric values and metadata; apply the
   existing `EDS` to `EDS_SEM` compatibility change only to the exact
   `SIGNALTYPE` field, after confirming it is still needed for consumers.
   Make existing-output and `--overwrite` behavior explicit and consistent,
   avoid collisions, report malformed candidates with paths, and ensure a
   failed write cannot leave a partial output. Do not silently skip failures.
   Test reruns, conflicts, malformed/empty data and original-file preservation.
   Limit validation to the supported XY variant; do not claim support for all
   EMSA formats.
3. **Integrate sample and site paths.** Resolve sample identity from the
   appropriate ancestor and retain site identity in plot and copied-spectrum
   names. Preserve old flat-layout names where unambiguous. Define deterministic
   collision handling for multiple sites and images, and avoid copying one
   output over another. Ensure the output directory exists before converting
   images and propagate overwrite consistently. Test flat and nested layouts,
   two sites, optional copy routing, and image collisions using temporary
   directories and a fake destination map. Do not copy to actual job folders
   during validation.

   **Blocked (no commit):** Site-aware names, copy routing, image collision
   checks, and multi-site measurement handling are implemented. The focused
   SEM/EDS tests passed (15), and the full suite passed (129; six warnings).
   A temporary copy of the supplied workbook and site retained 112 rows, created
   21 spectra and the site-named plot and image, and routed a test copy. Ruff
   format and lint passed. Repository-wide mypy still reports six errors in five
   unrelated Raman files, and deptry reports four existing dependency issues;
   required checks are not all green, so this step has not been committed.
4. **Exercise the batch pipeline and document usage.** Run the pipeline on a
   temporary copy of representative data, including the root workbook and a
   site with numbered spectra and notes. Verify fresh workbook outputs against
   the input rows and spot identifiers; 21 valid sample spectra convert and
   plot, notes remain unchanged, and generated files are routed unambiguously.
   Compare x/y arrays and key headers before and after conversion, and confirm
   existing-format behavior. Document the required batch-root input, output
   locations, overwrite rules, unsupported inputs, and any beam-measurement
   decision. Never run the mutating pipeline against the Dropbox originals.

5. **Account for pasted workbook data.** Before processing, inspect every
   worksheet and track source workbook, sheet and Excel row for candidate data
   rows through table detection, categorization, cleaning and sample splitting.
   Define candidate measurement rows using numeric cells or numeric-looking
   strings in measurement positions, while distinguishing headings, totals and
   notes. Report ambiguous rows for review rather than silently classifying
   them. Fail with actionable source locations for candidate rows outside a
   recognized table, on unsupported sheets, with missing or invalid sample/spot
   identifiers, or otherwise excluded from the intended output. Explicitly
   report oxide or other intentionally excluded tables and their counts rather
   than treating them as successfully exported weight rows. Detect invalid
   numeric values before coercion, report affected cells, and prevent silent
   loss. Reconcile input and output row counts per source and category, and
   report duplicate measurement identifiers for review rather than silently
   merging or dropping them. Take care that tracking fields do not change output
   tables or get converted to numbers.

   Test pasted rows before a header, an unrecognized or missing header, multiple
   sheets and tables, mixed or missing sample identifiers, nonnumeric cells,
   blank and note rows, duplicate identifiers, and legitimate oxide tables.
   Include a representative successful workbook and verify that the 112-row
   example reconciles in a fresh run. Ensure cached intermediate results cannot
   bypass validation without an explicit, visible indication that source data
   was not rechecked. This check flags suspicious and omitted rows; it cannot
   prove that the operator pasted every measurement or that a valid number is
   scientifically correct.

   **Blocked (no commit):** Workbook safeguards were implemented and the real
   workbook reconciled at 112 rows across seven samples. Focused tests passed
   (10), and the full test suite passed (124; five existing SciPy warnings).
   `ruff check --fix --unsafe-fixes .` and `ruff check .` passed. `ruff format .`
   ran with the unrelated pre-existing spectrum-converter edit protected;
   final `ruff format --check .` reports that protected file. `mypy .` reports
   six errors in five unrelated Raman files, and `deptry .` reports four
   existing dependency issues. The required checks are therefore not all green;
   resolve those existing issues or obtain approval before committing this step.

For each implementation step, run focused tests and the repository's required
Python quality checks before its local commit, protect pre-existing work, and
record the actual checks and commit hash here after the commit exists. If a
required check is blocked or fails for an established pre-existing reason,
stop and report it rather than claiming completion.

## Decisions and limits

- Should `Beam Measurement 2.Txt` be plotted and copied with numbered sample
  spots, or handled separately? The supplied target site does not contain one.
- Are there other new exports, including different spectral data types, multiple
  sites, or changed quantification tables? Inspect examples before extending
  support or changing spreadsheet parsing.
- Confirm whether external software still requires `EDS_SEM` and the desired
  names for multi-site deliverables before finalizing those interfaces.
