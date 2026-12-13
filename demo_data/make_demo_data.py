"""Generate two synthetic power-line datasets for testing the toolkit.

Creates inside <output_dir>/ (default: demo_lines/):
  1) line_01_raw_clean/
       point_clouds/line_01_raw_clean.las
       vectors/line_01_raw_clean_pylons.shp
     -> Clean geometry with ground (2), low/medium vegetation (3, 4),
        conductors (14), insulators (18), pylon clouds (45), and wire
        attachment points (44).
     -> Includes straight, leaning (tilted), and two-legged portal pylons,
        and intentionally has NO top (40/41) or bottom (42/43) points so you
        can generate them using `extract_top_bottom_points.py`.

  2) line_02_qc_errors/
       point_clouds/line_02_qc_errors.las
       vectors/line_02_qc_errors_pylons.shp
     -> Complete classification WITH intentional errors so `validate_classification.py`
        flags them clearly in QC_REPORT.txt and <error_type>.shp:
          * Pylon 1 (ON, monopole) : wrong bottom class (43 instead of 42) +
                                     only 2 attachment points instead of 3
          * Pylon 2 (P, lattice)   : wrong top class (40 instead of 41) +
                                     1 attachment sitting on forbidden wire class 15
          * Pylon 3 (ON, monopole) : missing top point + missing bottom point
          * External pylon (46)    : missing top point + forbidden bottom point

Coordinates are placed in realistic EPSG:2180 (PUWG 1992) space.

Usage:
    python demo_data/make_demo_data.py [output_dir]
"""
import os
import sys

import geopandas as gpd
import laspy
import numpy as np
from shapely.geometry import Point

# ==============================================================================
# CLASS SCHEME
# ==============================================================================
CLASS_GROUND = 2
CLASS_LOW_VEG = 3
CLASS_MED_VEG = 4
CLASS_WIRE = 14
CLASS_WIRE_FORBIDDEN = 15
CLASS_INSULATOR = 18
CLASS_TOP_NON_LATTICE = 40
CLASS_TOP_LATTICE = 41
CLASS_BASE_STRAIN = 42
CLASS_BASE_SUSPENSION = 43
CLASS_ATTACHMENT = 44
CLASS_PYLON = 45
CLASS_EXTERNAL_PYLON = 46

H = 18.0
GROUND_Z = 120.0
CROSSARM_OFFSETS = (-1.6, 0.0, 1.6)
INSULATOR_LEN = 1.2


def monopole_points(rng, x, y, yaw=0.0, lean_x=0.0, lean_y=0.0):
    """Single steel/concrete pole + crossarm perpendicular to line azimuth `yaw`."""
    top_h = H + 1.5
    z = rng.uniform(0, top_h, 480)
    frac = z / top_h
    pts = np.c_[
        x + lean_x * frac + rng.normal(0, 0.10, 480),
        y + lean_y * frac + rng.normal(0, 0.10, 480),
        z,
    ]
    # Explicit peak point at the top of the pole shaft
    peak = np.array([[x + lean_x, y + lean_y, top_h]])

    nx, ny = -np.sin(yaw), np.cos(yaw)
    t = rng.uniform(-1.8, 1.8, 100)
    arm_frac = H / top_h
    arm = np.c_[
        x + lean_x * arm_frac + nx * t + rng.normal(0, 0.06, 100),
        y + lean_y * arm_frac + ny * t + rng.normal(0, 0.06, 100),
        H + rng.normal(0, 0.05, 100),
    ]
    return np.vstack([pts, peak, arm])


def portal_points(rng, x, y, yaw=0.0, lean_x=0.0, lean_y=0.0):
    """Two-legged portal pylon (H-frame) + crossarm perpendicular to line azimuth `yaw`."""
    top_h = H + 1.0
    nx, ny = -np.sin(yaw), np.cos(yaw)
    legs = []
    for leg_off in (-1.5, 1.5):
        z = rng.uniform(0, top_h, 360)
        frac = z / top_h
        lx = x + nx * leg_off + lean_x * frac + rng.normal(0, 0.08, 360)
        ly = y + ny * leg_off + lean_y * frac + rng.normal(0, 0.08, 360)
        legs.append(np.c_[lx, ly, z])
        # Explicit peak point on each leg
        legs.append(np.array([[x + nx * leg_off + lean_x, y + ny * leg_off + lean_y, top_h]]))

    t = rng.uniform(-2.4, 2.4, 150)
    arm_frac = H / top_h
    arm = np.c_[
        x + lean_x * arm_frac + nx * t + rng.normal(0, 0.06, 150),
        y + lean_y * arm_frac + ny * t + rng.normal(0, 0.06, 150),
        H + rng.normal(0, 0.05, 150),
    ]
    return np.vstack(legs + [arm])


def lattice_points(rng, x, y, yaw=0.0, lean_x=0.0, lean_y=0.0):
    """Four-legged tapering steel lattice tower + crossarm."""
    n = 2600
    top_h = H + 4.0
    zs = rng.uniform(0, top_h, n)
    frac = zs / top_h
    half = 1.2 + 0.8 * (1.0 - frac)
    side = rng.integers(0, 4, n)
    t = rng.uniform(-1.0, 1.0, n) * half
    px = np.where(side < 2, t, np.where(side == 2, -half, half))
    py = np.where(side >= 2, t, np.where(side == 0, -half, half))
    c, s = np.cos(yaw), np.sin(yaw)
    rx = x + lean_x * frac + c * px - s * py + rng.normal(0, 0.03, n)
    ry = y + lean_y * frac + s * px + c * py + rng.normal(0, 0.03, n)

    nx, ny = -np.sin(yaw), np.cos(yaw)
    at = rng.uniform(-2.0, 2.0, 140)
    arm_frac = H / top_h
    arm = np.c_[
        x + lean_x * arm_frac + nx * at + rng.normal(0, 0.06, 140),
        y + lean_y * arm_frac + ny * at + rng.normal(0, 0.06, 140),
        H + rng.normal(0, 0.05, 140),
    ]
    return np.vstack([np.c_[rx, ry, zs], arm])


def build_insulators_and_attachments(rng, x, y, arm_z, typ, dir_in, dir_out):
    """Generate insulator point clouds (class 18) and wire attachment points (class 44).

    Phase order is strictly preserved (-1.6, 0.0, +1.6) from left to right along
    the forward line direction so conductors never cross between pylons.
    * Suspension pylon (P): 3 vertical hanging insulator strings (3 attachments).
    * Strain pylon (ON):
        - dead-end (1 active span): 3 tension strings (3 attachments)
        - intermediate/angle (2 active spans): 6 tension strings (3 incoming + 3 outgoing = 6 attachments)
    """
    ins_pts = []
    att_pts = []

    if typ == "P":
        ref_dir = dir_out if dir_out is not None else (-dir_in[0], -dir_in[1])
        nx, ny = -ref_dir[1], ref_dir[0]
        for off in CROSSARM_OFFSETS:
            ax = x + nx * off
            ay = y + ny * off
            zs = np.linspace(arm_z, arm_z - INSULATOR_LEN, 28)
            ins_pts.append(np.c_[
                ax + rng.normal(0, 0.025, len(zs)),
                ay + rng.normal(0, 0.025, len(zs)),
                zs,
            ])
            att_pts.append([ax, ay, arm_z - INSULATOR_LEN])
    else:
        # Strain pylon (ON): tension strings point along the insulator axis (`ins_dir`),
        # while crossarm offsets use the forward line normal (`fwd_dir`) so phase 0, 1, 2
        # stay on the same side of the corridor and never swap left/right.
        sides = []
        if dir_in is not None:
            # Incoming span arrives along (-dir_in); insulator points toward previous pylon (`dir_in`)
            fwd_in = (-dir_in[0], -dir_in[1])
            sides.append((dir_in, fwd_in))
        if dir_out is not None:
            # Outgoing span leaves along `dir_out`; insulator points toward next pylon (`dir_out`)
            sides.append((dir_out, dir_out))

        for ins_dir, fwd_dir in sides:
            ux, uy = ins_dir[0], ins_dir[1]
            nx, ny = -fwd_dir[1], fwd_dir[0]
            for off in CROSSARM_OFFSETS:
                bx = x + nx * off
                by = y + ny * off
                s = np.linspace(0.0, INSULATOR_LEN, 30)
                ix = bx + ux * s + rng.normal(0, 0.025, len(s))
                iy = by + uy * s + rng.normal(0, 0.025, len(s))
                iz = arm_z - 0.15 * (s / INSULATOR_LEN) + rng.normal(0, 0.02, len(s))
                ins_pts.append(np.c_[ix, iy, iz])
                att_pts.append([bx + ux * INSULATOR_LEN, by + uy * INSULATOR_LEN, arm_z - 0.15])

    return np.vstack(ins_pts), np.array(att_pts)


def unit_vec(p_from, p_to):
    dx = p_to[0] - p_from[0]
    dy = p_to[1] - p_from[1]
    norm = float(np.hypot(dx, dy))
    return (dx / norm, dy / norm) if norm > 0 else (1.0, 0.0)


def generate_vegetation(rng, x_min, x_max, y_min, y_max, corridor_pts):
    """Generate realistic low (class 3) and medium (class 4) corridor vegetation."""
    veg_xyz, veg_cls = [], []

    # Low grass/herbs scattered across the corridor (class 3)
    n_low = 6000
    lx = rng.uniform(x_min, x_max, n_low)
    ly = rng.uniform(y_min, y_max, n_low)
    lz = GROUND_Z + rng.uniform(0.15, 0.55, n_low)
    veg_xyz.append(np.c_[lx, ly, lz])
    veg_cls.append(np.full(n_low, CLASS_LOW_VEG))

    # Medium shrubs / bushes (class 4) placed mainly along corridor edges
    n_bushes = 38
    for _ in range(n_bushes):
        bx = rng.uniform(x_min + 8.0, x_max - 8.0)
        # Keep shrubs mostly outside the central 7 m conductor axis
        side = -1.0 if rng.random() < 0.5 else 1.0
        ref_y = float(np.interp(bx, corridor_pts[:, 0], corridor_pts[:, 1]))
        by = ref_y + side * rng.uniform(8.0, 32.0)
        by = float(np.clip(by, y_min + 3.0, y_max - 3.0))

        rad = rng.uniform(1.5, 3.8)
        height = rng.uniform(1.2, 3.4)
        n_pts = int(rng.integers(55, 110))
        angles = rng.uniform(0, 2 * np.pi, n_pts)
        r = rad * np.sqrt(rng.uniform(0, 1, n_pts))
        px = bx + r * np.cos(angles)
        py = by + r * np.sin(angles)
        pz = GROUND_Z + height * (1.0 - (r / rad) ** 2) * rng.uniform(0.4, 1.0, n_pts)
        veg_xyz.append(np.c_[px, py, pz])
        veg_cls.append(np.full(n_pts, CLASS_MED_VEG))

    return np.vstack(veg_xyz), np.concatenate(veg_cls)


def generate_line(
    out_dir,
    line_name,
    pylons_spec,
    include_top_bottom=False,
    inject_qc_errors=False,
    seed=42,
):
    rng = np.random.default_rng(seed)
    pc_dir = os.path.join(out_dir, "point_clouds")
    vec_dir = os.path.join(out_dir, "vectors")
    os.makedirs(pc_dir, exist_ok=True)
    os.makedirs(vec_dir, exist_ok=True)

    xyz, cls = [], []

    n_pylons = len(pylons_spec)
    pylon_attachments_full = []

    for i, spec in enumerate(pylons_spec):
        x, y, kind, typ = spec[:4]
        lean_x = spec[4] if len(spec) > 4 else 0.0
        lean_y = spec[5] if len(spec) > 5 else 0.0

        dir_in = unit_vec(pylons_spec[i - 1], pylons_spec[i]) if i > 0 else None
        dir_out = unit_vec(pylons_spec[i], pylons_spec[i + 1]) if i < n_pylons - 1 else None
        # Insulator on incoming side points backward toward previous pylon (-dir_in)
        ins_in = (-dir_in[0], -dir_in[1]) if dir_in is not None else None
        ins_out = dir_out

        ref_dir = dir_out if dir_out is not None else dir_in
        yaw = float(np.arctan2(ref_dir[1], ref_dir[0]))

        if kind == "lattice":
            pts = lattice_points(rng, x, y, yaw, lean_x, lean_y)
            top_h = H + 4.0
        elif kind == "portal":
            pts = portal_points(rng, x, y, yaw, lean_x, lean_y)
            top_h = H + 1.0
        else:
            pts = monopole_points(rng, x, y, yaw, lean_x, lean_y)
            top_h = H + 1.5

        pts[:, 2] += GROUND_Z
        xyz.append(pts)
        cls.append(np.full(len(pts), CLASS_PYLON))

        top_z = float(pts[:, 2].max())
        arm_z = GROUND_Z + H
        arm_frac = H / top_h
        arm_x = x + lean_x * arm_frac
        arm_y = y + lean_y * arm_frac

        ins_xyz, att_xyz = build_insulators_and_attachments(
            rng, arm_x, arm_y, arm_z, typ, ins_in, ins_out
        )
        xyz.append(ins_xyz)
        cls.append(np.full(len(ins_xyz), CLASS_INSULATOR))

        # Keep full 3-phase geometry for wire generation so all 3 conductors are always drawn
        pylon_attachments_full.append(att_xyz)

        # Apply intentional attachment defects on line_02_qc_errors (only to exported class 44 points)
        att_exported = att_xyz[:2] if (inject_qc_errors and i == 0) else att_xyz
        xyz.append(att_exported)
        cls.append(np.full(len(att_exported), CLASS_ATTACHMENT))

        if include_top_bottom:
            top_x, top_y = x + lean_x, y + lean_y
            if not inject_qc_errors:
                top_cls = CLASS_TOP_LATTICE if kind == "lattice" else CLASS_TOP_NON_LATTICE
                base_cls = CLASS_BASE_STRAIN if typ == "ON" else CLASS_BASE_SUSPENSION
                xyz.append(np.array([[top_x, top_y, top_z], [x, y, GROUND_Z]]))
                cls.append(np.array([top_cls, base_cls]))
            else:
                if i == 0:
                    # Pylon 1 (ON, monopole): valid top (40), WRONG bottom (43 suspension instead of 42 strain)
                    xyz.append(np.array([[top_x, top_y, top_z], [x, y, GROUND_Z]]))
                    cls.append(np.array([CLASS_TOP_NON_LATTICE, CLASS_BASE_SUSPENSION]))
                elif i == 1:
                    # Pylon 2 (P, lattice): WRONG top (40 non-lattice instead of 41 lattice), valid bottom (43)
                    xyz.append(np.array([[top_x, top_y, top_z], [x, y, GROUND_Z]]))
                    cls.append(np.array([CLASS_TOP_NON_LATTICE, CLASS_BASE_SUSPENSION]))
                elif i == 2:
                    # Pylon 3 (ON, monopole): MISSING top point AND MISSING bottom point
                    pass

    # Conductors connecting all 3 phase attachment points between consecutive pylons
    for i in range(n_pylons - 1):
        att_start = pylon_attachments_full[i][-3:]
        att_end = pylon_attachments_full[i + 1][:3]
        for phase_idx in range(3):
            p1 = att_start[phase_idx]
            p2 = att_end[phase_idx]
            t = np.linspace(0, 1, 320)
            wx = p1[0] + (p2[0] - p1[0]) * t
            wy = p1[1] + (p2[1] - p1[1]) * t
            wz = p1[2] + (p2[2] - p1[2]) * t - 3.8 * np.sin(np.pi * t)
            xyz.append(np.c_[wx, wy, wz])

            # On line_02_qc_errors, make phase 0 of span 1->2 a forbidden wire class (15)
            # so attachment on Pylon 2 triggers `attachment_class_err`
            if inject_qc_errors and i == 1 and phase_idx == 0:
                cls.append(np.full(len(t), CLASS_WIRE_FORBIDDEN))
            else:
                cls.append(np.full(len(t), CLASS_WIRE))

    # Add an out-of-scope external pylon (class 46) on the QC error line to test external-pylon rules
    all_x = [p[0] for p in pylons_spec]
    all_y = [p[1] for p in pylons_spec]
    if inject_qc_errors:
        ext_x, ext_y = pylons_spec[-1][0] + 95.0, pylons_spec[-1][1] + 20.0
        all_x.append(ext_x)
        all_y.append(ext_y)
        ext_pts = monopole_points(rng, ext_x, ext_y, 0.0)
        ext_pts[:, 2] += GROUND_Z
        xyz.append(ext_pts)
        cls.append(np.full(len(ext_pts), CLASS_EXTERNAL_PYLON))
        # Deliberate QC errors on external pylon: NO top point + has a bottom point (43)
        xyz.append(np.array([[ext_x, ext_y, GROUND_Z]]))
        cls.append(np.array([CLASS_BASE_SUSPENSION]))

    # Ground surface (class 2) and vegetation (classes 3 & 4) covering ALL pylons including external
    x_min, x_max = min(all_x) - 40.0, max(all_x) + 40.0
    y_min, y_max = min(all_y) - 40.0, max(all_y) + 40.0
    n_ground = 30000
    gx = rng.uniform(x_min, x_max, n_ground)
    gy = rng.uniform(y_min, y_max, n_ground)
    xyz.append(np.c_[gx, gy, GROUND_Z + rng.normal(0, 0.05, n_ground)])
    cls.append(np.full(n_ground, CLASS_GROUND))

    corridor_pts = np.array([[p[0], p[1]] for p in pylons_spec])
    veg_xyz, veg_cls = generate_vegetation(rng, x_min, x_max, y_min, y_max, corridor_pts)
    xyz.append(veg_xyz)
    cls.append(veg_cls)

    xyz = np.vstack(xyz)
    cls = np.concatenate(cls).astype(np.uint8)

    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = [0.001] * 3
    header.offsets = xyz.min(axis=0)
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    las.classification = cls
    las_path = os.path.join(pc_dir, f"{line_name}.las")
    las.write(las_path)

    gdf = gpd.GeoDataFrame(
        {
            "pylon_id": [str(i + 1) for i in range(n_pylons)],
            "pylon_type": [p[3] for p in pylons_spec],
        },
        geometry=[Point(p[0], p[1]) for p in pylons_spec],
        crs="EPSG:2180",
    )
    shp_path = os.path.join(vec_dir, f"{line_name}_pylons.shp")
    gdf.to_file(shp_path)
    return las_path, shp_path


def main(root_out="demo_lines"):
    # Realistic EPSG:2180 (PUWG 1992) coordinates (central Poland)
    # Tuple format: (x, y, kind, pylon_type, lean_x, lean_y)
    # Line 1: Clean raw geometry (insulators + attachments, NO top/bottom classes)
    # Includes straight, leaning (tilted), and two-legged portal pylons to test top/bottom extraction
    line1_pylons = [
        (500000.0, 450000.0, "monopole", "ON",  0.00,  0.00),  # 1: straight end strain
        (500140.0, 450000.0, "monopole", "P",   0.80, -0.40),  # 2: leaning monopole (~0.89 m tilt)
        (500280.0, 450000.0, "portal",   "P",   0.00,  0.35),  # 3: two-legged H-frame portal (0.35 m tilt)
        (500420.0, 450000.0, "lattice",  "ON", -0.50,  0.50),  # 4: leaning angle lattice (~0.71 m tilt)
        (500545.0, 450065.0, "monopole", "ON",  0.00,  0.00),  # 5: straight end strain
    ]
    dir1 = os.path.join(root_out, "line_01_raw_clean")
    generate_line(
        dir1,
        "line_01_raw_clean",
        line1_pylons,
        include_top_bottom=False,
        inject_qc_errors=False,
        seed=42,
    )

    # Line 2: Complete classes WITH intentional QC errors
    line2_pylons = [
        (500000.0, 451000.0, "monopole", "ON", 0.0, 0.0),
        (500150.0, 451000.0, "lattice",  "P",  0.0, 0.0),
        (500300.0, 451000.0, "monopole", "ON", 0.0, 0.0),
    ]
    dir2 = os.path.join(root_out, "line_02_qc_errors")
    generate_line(
        dir2,
        "line_02_qc_errors",
        line2_pylons,
        include_top_bottom=True,
        inject_qc_errors=True,
        seed=99,
    )

    print("Synthetic demo lines written to:", os.path.abspath(root_out))
    print("  1) line_01_raw_clean -> CLEAN raw cloud (straight, leaning & portal pylons, NO top/bottom)")
    print("  2) line_02_qc_errors -> BROKEN cloud with seeded QC errors (wrong/missing top, bottom, attachments)")


if __name__ == "__main__":
    main(*(sys.argv[1:2]))