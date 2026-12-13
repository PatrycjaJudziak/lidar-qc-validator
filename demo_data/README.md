# Synthetic Demo Data Generator

Generates two synthetic overhead power-line datasets inside `<output_dir>/` (default: `demo_lines/`) in Polish coordinate system **EPSG:2180** (PUWG 1992):

1. **`line_01_raw_clean/`** — *Raw classified cloud ready for top/bottom generation (no errors)*
   * Contains ground (`2`), low/medium vegetation (`3`, `4`), 3-phase conductors (`14`), insulators (`18`), pylon structures (`45`), and wire attachment points (`44`).
   * **Does NOT contain top (`40`/`41`) or bottom (`42`/`43`) points**, so you can test `pylon_top_bottom_points/extract_top_bottom_points.py` generating them from scratch.
   * Includes all three structural types (**monopole**, **two-legged H-frame portal**, and **lattice tower**), both straight and intentionally leaning (tilted), as well as suspension (`P`, vertical insulators) and strain/angle (`ON`, double tension insulator strings) configurations.

2. **`line_02_qc_errors/`** — *Fully classified line with intentional QC errors*
   * Contains all classes including top (`40`/`41`) and bottom (`42`/`43`) points, ground/vegetation extending under the external pylon as well, plus seeded defects so `lidar_qc_validator/validate_classification.py` flags every major error type:
     * **Pylon 1 (`ON`, monopole):** wrong bottom class (`43` suspension instead of `42` strain) + only **2** exported attachment points instead of 3 (`bottom_wrong_class`, `attachment_count_err`), while all 3 conductors remain present.
     * **Pylon 2 (`P`, lattice tower):** wrong top class (`40` non-lattice instead of `41` lattice) + one attachment sitting on a forbidden wire class `15` (`top_wrong_class`, `attachment_class_err`).
     * **Pylon 3 (`ON`, monopole):** missing top point and missing bottom point (`top_missing`, `bottom_missing`).
     * **External pylon (`46`):** missing top point and has a forbidden bottom point (`external_pylon_no_top`, `external_pylon_has_bottom`).

## Usage

```bash
# Default output directory: demo_lines/
python demo_data/make_demo_data.py

# Or specify a custom root directory:
python demo_data/make_demo_data.py my_demo_batch