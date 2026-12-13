#!/usr/bin/env python3
"""QC of power-line LiDAR classification against a pylon vector layer.

For every pylon (point in the vector layer) the tool checks the classified
point cloud and reports what is missing or wrongly classified:

 1. Top point present (monopole/portal or lattice tower)           -> top_missing
 2. Top class matches the pylon geometry (lattice vs. non-lattice)  -> top_wrong_class
 3. Bottom point present and of the right kind                      -> bottom_missing /
    (strain pylon vs. suspension pylon)                                bottom_wrong_class
    The expected kind comes from the vector attribute (ON = strain, P = suspension);
    when the attribute is empty it is derived from the turning angle of the
    line at that pylon (first and last pylon are always strain pylons).
 4. Number of wire attachment points is allowed (3 or 6) and none of
    them sits on a forbidden wire class                              -> attachment_count_err /
                                                                        attachment_class_err
 5. External pylons (outside the project scope): must have a top point and
    must NOT have bottom points around them                          -> external_pylon_no_top /
                                                                        external_pylon_has_bottom
 6. LAS/LAZ version is 1.4 (otherwise the files are listed in wrong_las_version.txt)

Outputs (per line folder, in <line>/QC/):
    <error_type>.shp          error points, one file per error type
    wrong_las_version.txt     files with a version other than 1.4
and one summary report in the root folder: QC_REPORT.txt

Expected layout (either a single line or a folder of lines):
    <line>/point_clouds/   *.las / *.laz
    <line>/vectors/        *_pylons*.shp   (point layer with the pylons)

Usage:
    python validate_classification.py <root_dir>
"""
import argparse
import glob
import os
import re
from datetime import datetime

import geopandas as gpd
import laspy
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import Point
from sklearn.cluster import DBSCAN

# ==============================================================================
# CONFIGURATION  (the class numbers are an example scheme - adjust to your project)
# ==============================================================================
FOLDER_POINT_CLOUDS = "point_clouds"
FOLDER_VECTORS = "vectors"
FOLDER_QC_OUT = "QC"
PYLON_LAYER_KEYWORD = "pylons"   # vector files containing this word are the pylon layers

CLASS_TOP_NON_LATTICE = 40       # top point of a monopole or portal pylon
CLASS_TOP_LATTICE = 41           # top point of a lattice tower
CLASS_BASE_STRAIN = 42           # bottom point of a strain pylon
CLASS_BASE_SUSPENSION = 43       # bottom point of a suspension pylon
CLASS_ATTACHMENT = 44            # wire attachment point
CLASS_PYLON = 45                 # pylon cloud, in the project scope
CLASS_EXTERNAL_PYLON = 46        # pylon cloud, outside the project scope
CLASS_WIRE_OK = {14}
CLASS_WIRE_FORBIDDEN = {15, 16, 17}

ATTACHMENT_RADIUS = 11.0         # [m] attachments are counted within this radius
ALLOWED_ATTACHMENT_COUNTS = {3, 6}
TOP_RADIUS = 4.0                 # [m] search radius for top points
BOTTOM_RADIUS = 15.0             # [m] search radius for bottom points
MIN_WRONG_CLASS_POINTS = 1       # more points than this of the "other" class = error
TURN_ANGLE_MIN = 3.0             # [deg] turning angle above which a pylon counts as strain

EXTERNAL_CLUSTER_DIST = 6.0      # [m] external-pylon points closer than this = one pylon
EXTERNAL_TOP_RADIUS = 12.0       # [m]
EXTERNAL_BOTTOM_RADIUS = 15.0    # [m]

EXPECTED_LAS_VERSION = "1.4"
ID_FIELDS = ["pylon_id", "pole_id", "id", "number"]
TYPE_FIELDS = ["pylon_type", "pole_type", "structure", "type"]
# ==============================================================================

ERROR_TYPES = ["top_missing", "bottom_missing", "top_wrong_class", "bottom_wrong_class",
               "attachment_count_err", "attachment_class_err",
               "external_pylon_no_top", "external_pylon_has_bottom"]


# ------------------------------------------------------------------------------
# geometry helpers
# ------------------------------------------------------------------------------
def turning_angle(p1, p2, p3):
    """Deviation from a straight line at p2 [deg]; 0 = perfectly straight."""
    v1 = np.array(p1) - np.array(p2)
    v2 = np.array(p3) - np.array(p2)
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    return abs(180.0 - np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def is_lattice_tower(pts):
    """Lattice vs. monopole/portal from the 3D density of the mid-section (30-60 % of height)."""
    lx, ly, lz = pts[:, 0], pts[:, 1], pts[:, 2]
    z_min, z_max = lz.min(), lz.max()
    h = z_max - z_min
    mid = (lz > z_min + 0.3 * h) & (lz < z_min + 0.6 * h)
    if np.sum(mid) <= 15:
        return False
    dx = float(np.percentile(lx[mid], 98) - np.percentile(lx[mid], 2))
    dy = float(np.percentile(ly[mid], 98) - np.percentile(ly[mid], 2))
    dz = float(np.percentile(lz[mid], 98) - np.percentile(lz[mid], 2))
    volume = dx * dy * dz
    density = np.sum(mid) / volume if volume > 0 else 0.0
    if dx > 1.4 and dy > 1.4 and density > 2.5:
        return max(dx, dy) / min(dx, dy) < 1.8
    return False


def count_near(tree, x, y, r):
    return len(tree.query_ball_point([x, y], r=r)) if tree is not None else 0


def make_tree(points):
    return cKDTree(points[:, :2]) if len(points) > 0 else None


def find_column(columns, candidates):
    lower = {c.lower(): c for c in columns}
    return next((lower[c] for c in candidates if c in lower), None)


# ------------------------------------------------------------------------------
# data loading
# ------------------------------------------------------------------------------
def load_lidar(laz_files):
    """Read all tiles. Returns (points per class, wire points, files with wrong version)."""
    wanted = [CLASS_TOP_NON_LATTICE, CLASS_TOP_LATTICE, CLASS_BASE_STRAIN, CLASS_BASE_SUSPENSION,
              CLASS_ATTACHMENT, CLASS_PYLON, CLASS_EXTERNAL_PYLON]
    wire_classes = CLASS_WIRE_OK | CLASS_WIRE_FORBIDDEN
    chunks = {k: [] for k in wanted}
    wire_chunks, bad_version = [], []

    for path in laz_files:
        try:
            las = laspy.read(path)
        except Exception as exc:
            print(f"  !!! cannot read {os.path.basename(path)}: {exc}")
            continue
        if str(las.header.version) != EXPECTED_LAS_VERSION:
            bad_version.append(f"{os.path.basename(path)} (version: {las.header.version})")
        cls = np.asarray(las.classification)
        xyz = np.asarray(las.xyz)
        for k in wanted:
            m = cls == k
            if np.any(m):
                chunks[k].append(xyz[m])
        m = np.isin(cls, list(wire_classes))
        if np.any(m):
            wire_chunks.append(np.c_[xyz[m], cls[m]])

    pts = {k: (np.vstack(v) if v else np.empty((0, 3))) for k, v in chunks.items()}
    wires = np.vstack(wire_chunks) if wire_chunks else np.empty((0, 4))
    return pts, wires, bad_version


def unique_attachments(attach_xyz, wires):
    """Drop duplicate attachment points and tag each with the class of the nearest wire."""
    if len(attach_xyz) == 0:
        return np.empty((0, 3)), np.empty(0)
    df = pd.DataFrame(attach_xyz, columns=["X", "Y", "Z"])
    df = df.loc[~df[["X", "Y"]].round(2).duplicated()]
    xyz = df[["X", "Y", "Z"]].to_numpy()
    if len(wires) > 0:
        _, nearest = cKDTree(wires[:, :3]).query(xyz, k=1)
        wire_cls = wires[nearest, 3]
    else:
        wire_cls = np.full(len(xyz), next(iter(CLASS_WIRE_OK)))
    return xyz, wire_cls


def expected_base_classes(gdf, col_type):
    """Expected bottom class (strain / suspension) for every pylon, in line order."""
    n = len(gdf)
    xs, ys = gdf["sort_x"].to_numpy(), gdf["sort_y"].to_numpy()
    out = []
    for i in range(n):
        raw = gdf.iloc[i][col_type] if col_type else None
        text = "" if raw is None or pd.isna(raw) else str(raw).upper()
        tokens = set(re.findall(r"[A-Z0-9]+", text))
        if "ON" in tokens:                      # attribute wins: ON = strain pylon
            out.append(CLASS_BASE_STRAIN)
        elif "P" in tokens:                     # P = suspension pylon
            out.append(CLASS_BASE_SUSPENSION)
        elif i == 0 or i == n - 1:              # line ends are always strain pylons
            out.append(CLASS_BASE_STRAIN)
        else:
            angle = turning_angle((xs[i - 1], ys[i - 1]), (xs[i], ys[i]), (xs[i + 1], ys[i + 1]))
            out.append(CLASS_BASE_STRAIN if angle >= TURN_ANGLE_MIN else CLASS_BASE_SUSPENSION)
    return out


def sort_along_line(gdf):
    """Order pylons along the dominant axis of the line (assumes a roughly straight line)."""
    gdf = gdf.copy()
    gdf["sort_x"] = gdf.geometry.centroid.x
    gdf["sort_y"] = gdf.geometry.centroid.y
    spread_x = gdf["sort_x"].max() - gdf["sort_x"].min()
    spread_y = gdf["sort_y"].max() - gdf["sort_y"].min()
    return gdf.sort_values("sort_x" if spread_x > spread_y else "sort_y").reset_index(drop=True)


# ------------------------------------------------------------------------------
# the checks
# ------------------------------------------------------------------------------
class ErrorCollector:
    def __init__(self):
        self.records = {k: [] for k in ERROR_TYPES}
        self.messages = []

    def add(self, error_type, element_id, x, y, text, row=None):
        data = dict(row) if row is not None else {"id": element_id}
        data.update(error_type=error_type, error_desc=text, geometry=Point(x, y))
        self.records[error_type].append(data)

    def __bool__(self):
        return any(self.records.values())


def check_pylons(gdf, col_id, col_type, pts, wires, errors):
    """Checks 1-4 for every pylon of the vector layer. Returns the KD-trees of the markers."""
    trees = {
        "top_non_lattice": make_tree(pts[CLASS_TOP_NON_LATTICE]),
        "top_lattice": make_tree(pts[CLASS_TOP_LATTICE]),
        "bottom_strain": make_tree(pts[CLASS_BASE_STRAIN]),
        "bottom_suspension": make_tree(pts[CLASS_BASE_SUSPENSION]),
    }
    clouds = [pts[k] for k in (CLASS_EXTERNAL_PYLON, CLASS_PYLON) if len(pts[k]) > 0]
    all_cloud = np.vstack(clouds) if clouds else np.empty((0, 3))
    tree_cloud = make_tree(all_cloud)
    attach_xyz, attach_wire_cls = unique_attachments(pts[CLASS_ATTACHMENT], wires)

    gdf = gdf.copy()
    gdf["expected_base"] = expected_base_classes(gdf, col_type)
    drop = ["geometry", "expected_base", "sort_x", "sort_y"]

    for idx, row in gdf.iterrows():
        pylon_id = row[col_id] if col_id else idx
        want = row["expected_base"]
        type_txt = str(row[col_type]).strip().upper() if col_type and not pd.isna(row[col_type]) else "N/A"
        sx, sy = row.geometry.centroid.x, row.geometry.centroid.y
        reasons = []

        def report(kind, text):
            reasons.append(text)
            errors.add(kind, pylon_id, sx, sy, text, row.drop(labels=drop, errors="ignore"))

        n_top_nl = count_near(trees["top_non_lattice"], sx, sy, TOP_RADIUS)
        n_top_lat = count_near(trees["top_lattice"], sx, sy, TOP_RADIUS)
        n_strain = count_near(trees["bottom_strain"], sx, sy, BOTTOM_RADIUS)
        n_susp = count_near(trees["bottom_suspension"], sx, sy, BOTTOM_RADIUS)

        lattice = False
        if tree_cloud is not None:
            near = tree_cloud.query_ball_point([sx, sy], r=BOTTOM_RADIUS)
            if len(near) > 15:
                lattice = is_lattice_tower(all_cloud[near])

        # 1. top point missing
        if n_top_nl == 0 and n_top_lat == 0:
            report("top_missing", f"No top points at all (classes {CLASS_TOP_NON_LATTICE}/{CLASS_TOP_LATTICE})")

        # 2. bottom point missing or of the wrong kind
        if want == CLASS_BASE_STRAIN:
            other_n, other_cls = n_susp, CLASS_BASE_SUSPENSION
        else:
            other_n, other_cls = n_strain, CLASS_BASE_STRAIN
        if n_strain == 0 and n_susp == 0:
            report("bottom_missing", f"No bottom points at all for pylon type {type_txt} (class {want})")
        elif other_n >= MIN_WRONG_CLASS_POINTS:
            report("bottom_wrong_class",
                   f"Pylon type {type_txt} requires class {want}, but class {other_cls} found: {other_n} pts")

        # 3. top class vs. geometry
        if not lattice and n_top_lat > MIN_WRONG_CLASS_POINTS:
            report("top_wrong_class",
                   f"Geometrically NOT a lattice tower, but has lattice-tower top points "
                   f"(class {CLASS_TOP_LATTICE}): {n_top_lat}")
        elif lattice and n_top_nl > MIN_WRONG_CLASS_POINTS:
            report("top_wrong_class",
                   f"Geometrically a LATTICE TOWER, but has monopole/portal top points "
                   f"(class {CLASS_TOP_NON_LATTICE}): {n_top_nl}")

        # 4. wire attachments
        if len(attach_xyz) > 0:
            d = np.hypot(attach_xyz[:, 0] - sx, attach_xyz[:, 1] - sy)
            inside = d <= ATTACHMENT_RADIUS
            if int(np.sum(inside)) not in ALLOWED_ATTACHMENT_COUNTS:
                report("attachment_count_err", f"Wrong number of attachment points ({int(np.sum(inside))})")
            if CLASS_WIRE_FORBIDDEN & set(attach_wire_cls[inside]):
                report("attachment_class_err", "Attachment point on a forbidden wire class")
        else:
            report("attachment_count_err", "No attachment points around the pylon")

        if reasons:
            errors.messages.append(f"Pylon {pylon_id} -> " + " | ".join(reasons))

    return trees


def check_external_pylons(pts, trees, errors):
    """External pylons (outside the scope): need a top point, must not have bottom points."""
    cloud = pts[CLASS_EXTERNAL_PYLON]
    if len(cloud) == 0:
        return
    labels = DBSCAN(eps=EXTERNAL_CLUSTER_DIST, min_samples=1).fit(cloud[:, :2]).labels_

    for number, label in enumerate(sorted(set(labels)), start=1):
        group = cloud[labels == label]
        cx, cy, zmax = group[:, 0].mean(), group[:, 1].mean(), group[:, 2].max()

        if count_near(trees["top_non_lattice"], cx, cy, EXTERNAL_TOP_RADIUS) == 0 and \
                count_near(trees["top_lattice"], cx, cy, EXTERNAL_TOP_RADIUS) == 0:
            text = f"External pylon (Z_max {zmax:.2f} m) has no top point nearby."
            errors.add("external_pylon_no_top", number, cx, cy, text)
            errors.messages.append(f"External_pylon_{number} -> {text}")

        n_strain = count_near(trees["bottom_strain"], cx, cy, EXTERNAL_BOTTOM_RADIUS)
        n_susp = count_near(trees["bottom_suspension"], cx, cy, EXTERNAL_BOTTOM_RADIUS)
        if n_strain > 0 or n_susp > 0:
            text = (f"Bottom points found around an external pylon (r={EXTERNAL_BOTTOM_RADIUS} m): "
                    f"strain: {n_strain}, suspension: {n_susp}.")
            errors.add("external_pylon_has_bottom", number, cx, cy, text)
            errors.messages.append(f"External_pylon_{number} -> {text}")


# ------------------------------------------------------------------------------
# per-line driver
# ------------------------------------------------------------------------------
def find_pylon_layer(vector_dir):
    shps = glob.glob(os.path.join(vector_dir, "*.shp")) + glob.glob(os.path.join(vector_dir, "*.SHP"))
    shps = [f for f in shps if PYLON_LAYER_KEYWORD in os.path.basename(f).lower()]
    for path in shps:
        try:
            gdf = gpd.read_file(path)
        except Exception:
            continue
        if gdf.geometry.geom_type.isin(["Point", "MultiPoint"]).any():
            return gdf
    return None


def process_line(line_path):
    """Returns (status, details): status in {"ok", "errors", "skipped"}."""
    pc_dir = os.path.join(line_path, FOLDER_POINT_CLOUDS)
    vec_dir = os.path.join(line_path, FOLDER_VECTORS)
    if not (os.path.isdir(pc_dir) and os.path.isdir(vec_dir)):
        return "skipped", f"missing {FOLDER_POINT_CLOUDS} or {FOLDER_VECTORS} folder"

    gdf = find_pylon_layer(vec_dir)
    if gdf is None:
        return "skipped", "no point layer with pylons"
    laz_files = glob.glob(os.path.join(pc_dir, "*.la[sz]")) + glob.glob(os.path.join(pc_dir, "*.LA[SZ]"))
    if not laz_files:
        return "skipped", f"empty {FOLDER_POINT_CLOUDS} folder"

    out_dir = os.path.join(line_path, FOLDER_QC_OUT)
    os.makedirs(out_dir, exist_ok=True)

    pts, wires, bad_version = load_lidar(laz_files)
    version_report = os.path.join(out_dir, "wrong_las_version.txt")
    if bad_version:
        with open(version_report, "w", encoding="utf-8") as fh:
            fh.write(f"LAS/LAZ files with a version other than {EXPECTED_LAS_VERSION}:\n")
            fh.writelines(f"- {name}\n" for name in bad_version)
        print(f" -> {len(bad_version)} file(s) with wrong LAS version")
    elif os.path.exists(version_report):
        os.remove(version_report)

    gdf = sort_along_line(gdf)
    col_id = find_column(gdf.columns, ID_FIELDS)
    col_type = find_column(gdf.columns, TYPE_FIELDS)

    errors = ErrorCollector()
    trees = check_pylons(gdf, col_id, col_type, pts, wires, errors)
    check_external_pylons(pts, trees, errors)

    for kind, records in errors.records.items():
        if records:
            gpd.GeoDataFrame(records, crs=gdf.crs).to_file(
                os.path.join(out_dir, f"{kind}.shp"), geometry_type="Point")
            print(f" -> {kind}.shp ({len(records)} records)")

    if errors:
        errors.messages.sort(key=lambda t: int(next(iter(re.findall(r"\d+", t)), 999999)))
        return "errors", errors.messages
    return "ok", []


def write_report(root, ok, with_errors, skipped):
    path = os.path.join(root, "QC_REPORT.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("DETAILED CLASSIFICATION QC REPORT\n")
        fh.write(f"Date: {datetime.now():%Y-%m-%d %H:%M:%S}\n\n")
        fh.write(f"1. LINES WITHOUT ERRORS ({len(ok)}):\n")
        fh.writelines(f"   [OK] {name}\n" for name in ok)
        fh.write(f"\n2. LINES WITH ERRORS ({len(with_errors)}):\n")
        for name, msgs in with_errors.items():
            fh.write(f"   [FIX] {name} ({len(msgs)} anomalies)\n")
            fh.writelines(f"          > {m}\n" for m in msgs)
        fh.write("\n3. SKIPPED LINES:\n")
        fh.writelines(f"   [SKIPPED] {s}\n" for s in skipped)
    print(f"Report written to {path}")


def main(root):
    entries = os.listdir(root)
    if FOLDER_POINT_CLOUDS in entries or FOLDER_VECTORS in entries:
        lines = [root]                                   # root is a single line
    else:
        lines = sorted(
            os.path.join(root, d) for d in entries
            if os.path.isdir(os.path.join(root, d))
        )
    print(f"Found {len(lines)} line(s) to analyse.\n")

    ok, with_errors, skipped = [], {}, []
    for path in lines:
        name = os.path.basename(path)
        print("=" * 70 + f"\n LINE: {name}\n" + "=" * 70)
        status, details = process_line(path)
        if status == "ok":
            print(" -> line fully consistent with the classification matrix")
            ok.append(name)
        elif status == "errors":
            with_errors[name] = details
        else:
            skipped.append(f"{name} ({details})")
        print()
    write_report(root, ok, with_errors, skipped)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root_dir", help="a line folder, or a folder containing several lines")
    main(parser.parse_args().root_dir)
