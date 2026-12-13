# LiDAR Classification QC Validator

Automated quality-control (QC) validator for classified power-line LiDAR point clouds against vector pylon layers. Designed for both single-line checks and batch validation across entire multi-line projects (e.g., 50+ power lines).

## Checks performed

1. **Top point presence (`top_missing`):** Verifies that every pylon has a top marker (`40` or `41`) within `TOP_RADIUS` (`4.0 m`).
2. **Top class consistency (`top_wrong_class`):** Compares the 3D mid-section point density of the pylon cloud against the assigned top class (lattice `41` vs. monopole/portal `40`).
3. **Bottom point presence & type (`bottom_missing`, `bottom_wrong_class`):** Checks for strain (`42`) or suspension (`43`) base points within `BOTTOM_RADIUS` (`15.0 m`). Expected type is read from the `pylon_type` attribute (`ON` / `P`), or inferred automatically from line-end topology and turning angle (`>= 3.0°` = strain) if the attribute is empty.
4. **Wire attachments (`attachment_count_err`, `attachment_class_err`):** Counts deduplicated attachment points (`44`) within `ATTACHMENT_RADIUS` (`11.0 m`) against `ALLOWED_ATTACHMENT_COUNTS` (`{3, 6}`) and ensures none sit on forbidden wire classes (`15–17`).
5. **External pylons (`external_pylon_no_top`, `external_pylon_has_bottom`):** Clusters out-of-scope pylon clouds (`46`) via DBSCAN and verifies they have a top marker but no bottom markers.
6. **LAS format version (`wrong_las_version.txt`):** Flags any tile whose header version differs from `1.4`.

## Algorithms & Geometric Calculations

### 1. Line Turning Angle (Automatic Strain vs. Suspension Inference)
When the `pylon_type` attribute is missing, the validator orders pylons along the dominant corridor axis ($\Delta X$ vs. $\Delta Y$) and classifies interior pylons using the horizontal deflection angle $\theta$ between two consecutive spans ($\vec{v}_1 = P_{i-1} - P_i$ and $\vec{v}_2 = P_{i+1} - P_i$):

$$\theta = \left| 180^\circ - \arccos\left( \operatorname{clip}\left( \frac{\vec{v}_1 \cdot \vec{v}_2}{\|\vec{v}_1\| \|\vec{v}_2\|}, -1, 1 \right) \right) \right|$$

* **Line endpoints** ($i = 0$ or $i = n - 1$) and pylons with **$\theta \ge 3.0^\circ$** (`TURN_ANGLE_MIN`) are evaluated as **strain/angle pylons (`ON`, expected base class `42`)**.
* Pylons with **$\theta < 3.0^\circ$** are evaluated as **suspension pylons (`P`, expected base class `43`)**.

### 2. Lattice Tower vs. Non-Lattice Classification (3D Mid-Section Density)
To verify whether the top marker (`41` vs. `40`) matches the physical structure, the tool isolates pylon points within the **30%–60% height slice** ($z \in [z_{\min} + 0.3h,\; z_{\min} + 0.6h]$) to exclude ground noise and upper crossarms:

1. **Robust 3D Bounding Box** (using 2nd–98th percentiles to ignore outliers):
   $$\Delta x = P_{98}(x) - P_2(x), \quad \Delta y = P_{98}(y) - P_2(y), \quad \Delta z = P_{98}(z) - P_2(z)$$
2. **Volumetric Point Density & Aspect Ratio**:
   $$\rho_{3\text{D}} = \frac{N_{\text{mid}}}{\Delta x \cdot \Delta y \cdot \Delta z}, \qquad r_{\text{aspect}} = \frac{\max(\Delta x, \Delta y)}{\min(\Delta x, \Delta y)}$$
3. A structure is classified as a **lattice tower (`41`)** if $\Delta x > 1.4\text{ m}$, $\Delta y > 1.4\text{ m}$, $\rho_{3\text{D}} > 2.5\text{ pts/m}^3$, and $r_{\text{aspect}} < 1.8$; otherwise it is treated as a **monopole or portal pylon (`40`)**.

### 3. Spatial Indexing & Deduplication
* **2D/3D KD-Trees (`scipy.spatial.cKDTree`):** Used for $O(\log N)$ radius queries around each vector pylon (`TOP_RADIUS = 4.0 m`, `BOTTOM_RADIUS = 15.0 m`, `ATTACHMENT_RADIUS = 11.0 m`) and for matching each attachment point (`44`) to its nearest 3D conductor point (`14` vs. forbidden `15–17`).
* **Attachment Deduplication:** Points within `0.01 m` in XY (`round(2)`) are deduplicated before checking against `ALLOWED_ATTACHMENT_COUNTS = {3, 6}`.
* **External Pylon Clustering (`DBSCAN`):** Out-of-scope pylon points (`46`) are grouped into individual structures using 2D Euclidean clustering with $\varepsilon = 6.0\text{ m}$ (`min_samples = 1`).

## Output

* `<line>/QC/<error_type>.shp` — Point shapefiles created only for error types detected on that line (ready to drag-and-drop into QGIS).
* `<line>/QC/wrong_las_version.txt` — List of non-1.4 LAS/LAZ files (if any).
* `<root_dir>/QC_REPORT.txt` — Consolidated summary report across all processed lines (`[OK]`, `[FIX]`, `[SKIPPED]`).

## Usage

```bash
# Run on the generated demo lines (checks both line_01_raw_clean and line_02_qc_errors)
python lidar_qc_validator/validate_classification.py demo_lines

# Batch processing of 50+ lines in one command
python lidar_qc_validator/validate_classification.py path/to/all_lines
```
