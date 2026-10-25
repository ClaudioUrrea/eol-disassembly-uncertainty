"""
build_cell_station.py -- Builds a professional-looking RoboDK station,
cell_station_disassembly.rdk, for the human-robot disassembly cell referenced in
extract_motion_times.py and in the manuscript's stochastic model
(J = 5 joints/fasteners per product).

WHAT IT BUILDS (station tree)
  Station_Layout
    Table                          -- welded steel frame table, 1400x900x750 mm
    Pedestal                       -- 200 mm riser the robot is mounted on
    Safety_Perimeter               -- yellow/black hazard floor outline
    Fixture_Plate                  -- circular disassembly fixture, ON the
                                       table top (lower than the robot base,
                                       so the arm reaches down and across)
      Frame_Joint1 .. Frame_Joint5 -- one local frame per fastener/joint,
                                       arranged in a pentagon on the fixture
        Approach_JointN             -- 150 mm above the fastener, tool
                                        angled ~5 deg off vertical (avoids
                                        the UR wrist singularity of a
                                        perfectly straight-down approach)
        Grasp_JointN                -- at the fastener contact height
        Extract_JointN              -- 60 mm lift (extraction / unscrew stroke)
        Retract_JointN              -- 200 mm clearance height
    Sensor_Post + Inspection_Sensor -- imperfect inspector (sigma, psi in
                                       the model), mounted on a post so it
                                       is physically supported, not floating
    Parts_Bin                      -- non-destructive yield receptacle
    Operator_Zone                  -- shared HRC floor zone (human escalation)
  <UR10e robot>                    -- added from RoboDK's local library if
                                       found, else left for manual linking
    Gripper                        -- simple two-finger end effector mesh,
                                       attached at the flange so the robot
                                       is not a bare, tool-less arm

NOTE ON THE ROBOT
  RoboDK does not ship a scriptable "fetch UR10e from the internet" call
  that is stable across versions, so this script first looks for the
  robot already open in the station, then tries a short list of common
  local-library install paths, and if neither is found it prints exact
  instructions to drag "Universal Robots > UR10e" from RoboDK's Library
  panel and asks you to re-run this same script.

NOTE ON GEOMETRY (AddShape vs. AddFile)
  RoboDK's AddShape() wire protocol (AddShape2/4/5) varies by build and
  silently failed on some installs ("Invalid shape, a 3xN ... matrix must
  be provided"). This script sidesteps that entirely: every solid is
  written as a real ASCII STL mesh and imported with AddFile(), which is
  supported identically across every RoboDK version.

USAGE
  From this folder:  python build_cell_station.py
  (Robolink() auto-launches RoboDK if it is not already running.)
  Re-running is safe: Station_Layout is rebuilt fresh every time (so
  layout/color tweaks always take effect); the robot itself is kept and
  only repositioned, so it is not re-imported on every run.
"""
import os
import math
import argparse

from robolink import Robolink, ITEM_TYPE_ROBOT
from robodk import robomath as rm

# ----------------------------------------------------------------------
# Layout parameters (mm)
# ----------------------------------------------------------------------
TABLE_SIZE = (1400, 900, 750)        # sx, sy, sz -- top surface at z = 750
TABLE_CENTER = (0, 0, 0)
TABLE_TOP_THICKNESS = 40             # the table is legs + a thin top, NOT a
TABLE_LEG_RADIUS = 45                # solid block -- a solid block is wide
TABLE_LEG_INSET = 80                 # enough for the robot's own links to
                                      # visually clip through it while reaching
                                      # low targets near its own base

PEDESTAL_SIZE = (220, 220, 200)      # robot riser, on the table top
PEDESTAL_CENTER = (-450, -250, 750)
ROBOT_BASE_POSE = rm.transl(PEDESTAL_CENTER[0], PEDESTAL_CENTER[1],
                             PEDESTAL_CENTER[2] + PEDESTAL_SIZE[2])

FIXTURE_CENTER = (250, 150, 750)     # on the table top, lower than the robot
FIXTURE_RADIUS = 150                 # base -- gives a natural reach-down angle
FIXTURE_THICKNESS = 15

N_JOINTS = 5
PENTAGON_RADIUS = 100                 # mm, fastener ring radius on the fixture
APPROACH_HEIGHT = 150                 # mm above fastener
EXTRACT_LIFT = 60                     # mm extraction/unscrew stroke
RETRACT_HEIGHT = 200                  # mm above fastener, final clearance
APPROACH_TILT_DEG = 5                 # off perfectly-vertical, avoids the
                                       # UR wrist singularity at tool-Z-down

FASTENER_RADIUS = 14                  # visible bolt/fastener the gripper
FASTENER_HEIGHT = 30                  # actually closes on, centered exactly
                                       # at each Grasp target

BIN_CENTER = (-450, 300, 750)
BIN_SIZE = (220, 220, 150)

SENSOR_POST_RADIUS = 12
SENSOR_POST_HEIGHT = 300              # rises from the fixture up to the head
SENSOR_HEAD_SIZE = (90, 90, 50)

# Sensor is offset laterally to avoid gripper sweep path during approach/retract.
# Fixture is at (250, 150) with pentagon radius 100mm, gripper extends ±105mm
# from flange. Sensor is moved +350 mm along X to clear the workspace.
SENSOR_CENTER = (FIXTURE_CENTER[0] + 350, FIXTURE_CENTER[1], FIXTURE_CENTER[2])

OPERATOR_ZONE_CENTER = (0, -900, 0)
OPERATOR_ZONE_SIZE = (1400, 700, 4)

PERIMETER_SIZE = (1800, 2100, 3)
PERIMETER_CENTER = (0, -400, 0)
STRIPE_N = 16                          # hazard-stripe count around perimeter

GRIPPER_BASE_SIZE = (90, 90, 35)
GRIPPER_FINGER_SIZE = (18, 50, 70)
GRIPPER_FINGER_GAP = 56               # center-to-center separation, mm
GRIPPER_REACH = GRIPPER_BASE_SIZE[2] + GRIPPER_FINGER_SIZE[2]  # flange-face
                                       # to fingertip, along tool Z (mm) --
                                       # every target's flange z-offset must
                                       # be pushed back by this much so the
                                       # FINGERTIP (not the bare flange)
                                       # lands on the fastener/target point

COLOR_TABLE = [0.25, 0.27, 0.30, 1.0]
COLOR_PEDESTAL = [0.30, 0.32, 0.35, 1.0]
COLOR_FIXTURE = [0.55, 0.58, 0.62, 1.0]
COLOR_BIN = [0.15, 0.45, 0.70, 1.0]
COLOR_SENSOR = [0.85, 0.20, 0.20, 1.0]
COLOR_POST = [0.35, 0.35, 0.37, 1.0]
COLOR_OPERATOR = [0.95, 0.75, 0.10, 0.55]
COLOR_STRIPE_A = [0.95, 0.75, 0.05, 1.0]
COLOR_STRIPE_B = [0.08, 0.08, 0.08, 1.0]
COLOR_GRIPPER = [0.12, 0.12, 0.13, 1.0]
COLOR_FASTENER = [0.90, 0.40, 0.05, 1.0]

CANDIDATE_ROBOT_FILES = [
    r"C:\RoboDK\Library\UR10e.robot",
    r"C:\RoboDK\Library\robots\UR10e.robot",
    r"C:\RoboDK\Library\Universal Robots\UR10e.robot",
    r"C:\Program Files (x86)\RoboDK\Library\UR10e.robot",
    r"C:\Program Files\RoboDK\Library\UR10e.robot",
]


# ----------------------------------------------------------------------
# Geometry helpers: triangle meshes, centered locally, with an optional
# local offset so several primitives can be combined into one mesh.
# ----------------------------------------------------------------------
def _box_triangles(size, center=(0, 0, 0)):
    sx, sy, sz = (size[0] / 2.0, size[1] / 2.0, size[2] / 2.0)
    cx, cy, cz = center
    v = [
        [-sx, -sy, -sz], [sx, -sy, -sz], [sx, sy, -sz], [-sx, sy, -sz],
        [-sx, -sy, sz], [sx, -sy, sz], [sx, sy, sz], [-sx, sy, sz],
    ]
    v = [[p[0] + cx, p[1] + cy, p[2] + cz] for p in v]
    faces = [
        (0, 1, 2), (0, 2, 3),   # bottom
        (4, 6, 5), (4, 7, 6),   # top
        (0, 5, 1), (0, 4, 5),   # -Y side
        (1, 6, 2), (1, 5, 6),   # +X side
        (2, 7, 3), (2, 6, 7),   # +Y side
        (3, 4, 0), (3, 7, 4),   # -X side
    ]
    points = []
    for f in faces:
        for idx in f:
            points.append(v[idx])
    return points


def _cylinder_triangles(radius, height, n_sides=24, center=(0, 0, 0)):
    """Upright cylinder, centered locally, axis along Z."""
    cx, cy, cz = center
    pts = []
    top_z, bot_z = height / 2.0 + cz, -height / 2.0 + cz
    ring = [(radius * math.cos(2 * math.pi * i / n_sides) + cx,
             radius * math.sin(2 * math.pi * i / n_sides) + cy) for i in range(n_sides)]
    c_top, c_bot = (cx, cy, top_z), (cx, cy, bot_z)
    for i in range(n_sides):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % n_sides]
        pts += [[x0, y0, bot_z], [x1, y1, bot_z], [x1, y1, top_z]]
        pts += [[x0, y0, bot_z], [x1, y1, top_z], [x0, y0, top_z]]
        pts += [list(c_top), [x1, y1, top_z], [x0, y0, top_z]]
        pts += [list(c_bot), [x0, y0, bot_z], [x1, y1, bot_z]]
    return pts


STL_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_mesh_cache")


def _write_stl(path, points):
    """Writes an ASCII STL from a flat point list already grouped in
    triples (3 consecutive points = 1 triangle)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("solid shape\n")
        for i in range(0, len(points), 3):
            p0, p1, p2 = points[i], points[i + 1], points[i + 2]
            ux, uy, uz = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
            vx, vy, vz = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
            nx, ny, nz = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)
            norm = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
            nx, ny, nz = nx / norm, ny / norm, nz / norm
            f.write(f"  facet normal {nx:.6f} {ny:.6f} {nz:.6f}\n")
            f.write("    outer loop\n")
            for p in (p0, p1, p2):
                f.write(f"      vertex {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
            f.write("    endloop\n  endfacet\n")
        f.write("endsolid shape\n")


def _add_mesh(RDK, name, points, pose, color, parent=0):
    try:
        stl_path = os.path.join(STL_CACHE_DIR, f"{name}.stl")
        _write_stl(stl_path, points)
        item = RDK.AddFile(stl_path, parent)
        if not item.Valid():
            print(f"  [warn] AddFile returned an invalid item for '{name}'")
            return None
        item.setName(name)
        item.setPose(pose)
        item.setColor(color)
        return item
    except Exception as e:
        print(f"  [warn] could not build '{name}': {e}")
        return None


def add_box(RDK, name, size, pose, color, parent=0):
    return _add_mesh(RDK, name, _box_triangles(size), pose, color, parent)


def add_cylinder(RDK, name, radius, height, pose, color, parent=0):
    return _add_mesh(RDK, name, _cylinder_triangles(radius, height), pose, color, parent)


def delete_if_exists(RDK, name):
    item = RDK.Item(name)
    if item.Valid():
        item.Delete()


# ----------------------------------------------------------------------
# Robot discovery
# ----------------------------------------------------------------------
def find_or_load_robot(RDK):
    for candidate_name in ("UR10e", "UR10e Base", "UR 10e"):
        item = RDK.Item(candidate_name, ITEM_TYPE_ROBOT)
        if item.Valid():
            print(f"  Found existing robot in station: '{item.Name()}'")
            return item

    robots = RDK.ItemList(ITEM_TYPE_ROBOT)
    if robots:
        print(f"  Found existing robot in station: '{robots[0].Name()}'")
        return robots[0]

    for path in CANDIDATE_ROBOT_FILES:
        if os.path.isfile(path):
            print(f"  Loading robot from local library: {path}")
            robot = RDK.AddFile(path)
            if robot.Valid():
                robot.setName("UR10e")
                return robot

    print("  UR10e not found in the station and not in the common local")
    print("  library paths this script checks. Add it manually:")
    print("    1. In RoboDK: View > Library (or the right-hand panel).")
    print("    2. Search 'UR10e' (Universal Robots) and drag it into the station.")
    print("    3. Re-run:  python build_cell_station.py")
    return None


def build_gripper(RDK, robot):
    """A simple two-finger parallel gripper, combined into one mesh and
    attached directly at the robot flange so the arm is not tool-less."""
    delete_if_exists(RDK, "Gripper")
    bx, by, bz = GRIPPER_BASE_SIZE
    fx, fy, fz = GRIPPER_FINGER_SIZE
    base_top = bz
    finger_center_z = base_top + fz / 2.0
    pts = []
    pts += _box_triangles(GRIPPER_BASE_SIZE, center=(0, 0, bz / 2.0))
    pts += _box_triangles(GRIPPER_FINGER_SIZE,
                           center=(-GRIPPER_FINGER_GAP / 2.0, 0, finger_center_z))
    pts += _box_triangles(GRIPPER_FINGER_SIZE,
                           center=(GRIPPER_FINGER_GAP / 2.0, 0, finger_center_z))
    gripper = _add_mesh(RDK, "Gripper", pts, rm.eye(4), COLOR_GRIPPER, parent=robot)
    if gripper is not None:
        print("  Gripper (2-finger end effector) attached to the flange.")
    return gripper


# ----------------------------------------------------------------------
# Main build
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="cell_station_disassembly.rdk",
                         help="output .rdk filename (default: cell_station_disassembly.rdk)")
    args = parser.parse_args()

    RDK = Robolink()
    RDK.Render(False)
    try:
        RDK.ActiveStation().setName("cell_station_disassembly")
    except Exception as e:
        print(f"  [warn] could not rename active station: {e}")
    print("Connected to RoboDK. Building cell_station_disassembly ...")

    # Rebuild the static layout fresh every run so parameter tweaks always
    # take effect (deleting the frame cascades to all of its children).
    delete_if_exists(RDK, "Station_Layout")
    layout = RDK.AddFrame("Station_Layout", 0)
    layout.setPose(rm.eye(4))

    # --- Table: a thin top on 4 legs, NOT a solid block ------------------
    # A solid table body is wide/tall enough for the robot's own upper-arm
    # and forearm links to visually pass through it while reaching targets
    # close to its own base -- an open understructure removes that entirely.
    top_z = TABLE_CENTER[2] + TABLE_SIZE[2] - TABLE_TOP_THICKNESS / 2.0
    add_box(RDK, "Table_Top", (TABLE_SIZE[0], TABLE_SIZE[1], TABLE_TOP_THICKNESS),
            rm.transl(TABLE_CENTER[0], TABLE_CENTER[1], top_z), COLOR_TABLE, layout)
    leg_height = TABLE_SIZE[2] - TABLE_TOP_THICKNESS
    leg_x = TABLE_SIZE[0] / 2.0 - TABLE_LEG_INSET
    leg_y = TABLE_SIZE[1] / 2.0 - TABLE_LEG_INSET
    for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        add_cylinder(RDK, f"Table_Leg_{i+1}", TABLE_LEG_RADIUS, leg_height,
                     rm.transl(TABLE_CENTER[0] + sx * leg_x,
                               TABLE_CENTER[1] + sy * leg_y,
                               leg_height / 2.0),
                     COLOR_TABLE, layout)
    print("  Table added (thin top on 4 legs -- open understructure).")

    # --- Pedestal (robot riser, on the table top) ----------------------
    pedestal_pose = rm.transl(PEDESTAL_CENTER[0], PEDESTAL_CENTER[1],
                               PEDESTAL_CENTER[2] + PEDESTAL_SIZE[2] / 2.0)
    add_box(RDK, "Pedestal", PEDESTAL_SIZE, pedestal_pose, COLOR_PEDESTAL, layout)
    print("  Pedestal added.")

    # --- Hazard-striped safety perimeter (floor) ------------------------
    perim = RDK.AddFrame("Safety_Perimeter", layout)
    perim.setPose(rm.transl(*PERIMETER_CENTER))
    stripe_w = PERIMETER_SIZE[0] / STRIPE_N
    for i in range(STRIPE_N):
        x = -PERIMETER_SIZE[0] / 2.0 + stripe_w * (i + 0.5)
        color = COLOR_STRIPE_A if i % 2 == 0 else COLOR_STRIPE_B
        add_box(RDK, f"Stripe_{i+1:02d}",
                (stripe_w * 0.92, PERIMETER_SIZE[1], PERIMETER_SIZE[2]),
                rm.transl(x, 0, PERIMETER_SIZE[2] / 2.0), color, perim)
    print("  Safety perimeter (hazard stripes) added.")

    # --- Circular disassembly fixture on the table -----------------------
    add_cylinder(RDK, "Fixture_Plate", FIXTURE_RADIUS, FIXTURE_THICKNESS,
                 rm.transl(FIXTURE_CENTER[0], FIXTURE_CENTER[1],
                           FIXTURE_CENTER[2] + FIXTURE_THICKNESS / 2.0),
                 COLOR_FIXTURE, layout)
    print(f"  Fixture plate added (radius {FIXTURE_RADIUS} mm).")

    # --- Parts bin -------------------------------------------------------
    add_box(RDK, "Parts_Bin", BIN_SIZE,
            rm.transl(BIN_CENTER[0], BIN_CENTER[1],
                      BIN_CENTER[2] + BIN_SIZE[2] / 2.0),
            COLOR_BIN, layout)
    print("  Parts bin added.")

    # --- Inspection sensor on a support post (sigma, psi in the model) ---
    # Sensor is positioned laterally away from the fixture to avoid colliding with
    # the gripper's approach/retract envelope.
    post_center_z = SENSOR_CENTER[2] + SENSOR_POST_HEIGHT / 2.0
    add_cylinder(RDK, "Sensor_Post", SENSOR_POST_RADIUS, SENSOR_POST_HEIGHT,
                 rm.transl(SENSOR_CENTER[0], SENSOR_CENTER[1], post_center_z),
                 COLOR_POST, layout)
    head_z = SENSOR_CENTER[2] + SENSOR_POST_HEIGHT + SENSOR_HEAD_SIZE[2] / 2.0
    add_box(RDK, "Inspection_Sensor", SENSOR_HEAD_SIZE,
            rm.transl(SENSOR_CENTER[0], SENSOR_CENTER[1], head_z),
            COLOR_SENSOR, layout)
    print(f"  Inspection sensor (on its support post) added at offset "
          f"({SENSOR_CENTER[0]-FIXTURE_CENTER[0]} mm from fixture center).")

    # --- Operator (HRC) floor zone -----------------------------------------
    add_box(RDK, "Operator_Zone", OPERATOR_ZONE_SIZE,
            rm.transl(OPERATOR_ZONE_CENTER[0], OPERATOR_ZONE_CENTER[1],
                      OPERATOR_ZONE_CENTER[2] + OPERATOR_ZONE_SIZE[2] / 2.0),
            COLOR_OPERATOR, layout)
    print("  Operator (HRC escalation) zone added.")

    # --- Robot: reposition on the pedestal, then attach the gripper -------
    # A robot mechanism's own Pose is fixed relative to its parent "Base"
    # frame (RoboDK refuses to move the mechanism item directly -- that is
    # the "Can not move to the given position" warning). The whole robot
    # is repositioned by moving that parent Base frame instead.
    robot = find_or_load_robot(RDK)
    if robot is not None:
        base_item = robot.Parent()
        if base_item.Valid() and base_item.Name() != robot.Name():
            base_item.setPose(ROBOT_BASE_POSE)
            print(f"  Robot base frame ('{base_item.Name()}') moved to the pedestal.")
        else:
            robot.setPose(ROBOT_BASE_POSE)
        build_gripper(RDK, robot)

    # --- Per-joint frames and the 20 motion targets ------------------------
    print(f"  Creating {N_JOINTS} joint frames x 4 targets each ...")
    unreachable = []
    tilt = rm.rotx(math.radians(180 - APPROACH_TILT_DEG)) * rm.rotz(math.radians(15))
    for j in range(1, N_JOINTS + 1):
        angle = 2 * math.pi * (j - 1) / N_JOINTS
        jx = FIXTURE_CENTER[0] + PENTAGON_RADIUS * math.cos(angle)
        jy = FIXTURE_CENTER[1] + PENTAGON_RADIUS * math.sin(angle)
        jz = FIXTURE_CENTER[2] + FIXTURE_THICKNESS

        frame_name = f"Frame_Joint{j}"
        frame_pose = rm.transl(jx, jy, jz)
        frame = RDK.AddFrame(frame_name, layout)
        frame.setPose(frame_pose)

        # Visible fastener the gripper is meant to grasp -- centered exactly
        # at the Grasp target (z_offset=0 below), half embedded in the
        # fixture, half proud of it, so it is obvious what the tool closes
        # on instead of grasping bare, unmarked fixture surface.
        add_cylinder(RDK, f"Fastener_Joint{j}", FASTENER_RADIUS, FASTENER_HEIGHT,
                     rm.eye(4), COLOR_FASTENER, frame)

        # Each value is where the GRIPPER FINGERTIP should be, in fixture-
        # surface terms (0 = fastener). The flange itself must be driven
        # to fingertip_z + GRIPPER_REACH so the physically-mounted gripper
        # (which extends GRIPPER_REACH past the flange) ends up there.
        segments = {
            "Approach": APPROACH_HEIGHT + GRIPPER_REACH,
            "Grasp": 0 + GRIPPER_REACH,
            "Extract": EXTRACT_LIFT + GRIPPER_REACH,
            "Retract": RETRACT_HEIGHT + GRIPPER_REACH,
        }
        for seg_name, z_offset in segments.items():
            tgt_name = f"{seg_name}_Joint{j}"
            target = RDK.AddTarget(tgt_name, frame, robot)
            target.setAsCartesianTarget()
            target.setPose(rm.transl(0, 0, z_offset) * tilt)

            if robot is not None:
                try:
                    pose_wrt_robot = target.PoseWrt(robot)
                    joints = robot.SolveIK(pose_wrt_robot)
                    if joints is None or len(joints) == 0:
                        unreachable.append(tgt_name)
                except Exception:
                    pass

    # --- Safe_Home: a single overhead waypoint, well clear of the pedestal
    # top (world Z=950), the sensor post top (world Z~1065) and the table
    # top (world Z=750), tool pointing straight down. extract_motion_times.py
    # routes through this named target before/after every joint instead of
    # jumping directly between fixture-level targets or from the robot's
    # library "home" pose, which is what swept the arm through the cell
    # geometry and triggered the collision stop.
    print("  Creating Safe_Home overhead waypoint ...")
    SAFE_HOME_Z = 1400
    safe_home_frame = RDK.AddFrame("Frame_SafeHome", layout)
    safe_home_frame.setPose(rm.transl(FIXTURE_CENTER[0], FIXTURE_CENTER[1], SAFE_HOME_Z))
    safe_home_target = RDK.AddTarget("Safe_Home", safe_home_frame, robot)
    safe_home_target.setAsCartesianTarget()
    safe_home_target.setPose(rm.rotx(math.pi))
    if robot is not None:
        try:
            joints = robot.SolveIK(safe_home_target.PoseWrt(robot))
            if joints is None or len(joints) == 0:
                print("  [warn] Safe_Home failed the IK reachability check.")
            else:
                print("  Safe_Home passed the IK reachability check.")
        except Exception as e:
            print(f"  [warn] could not check Safe_Home reachability: {e}")

    if robot is not None:
        if unreachable:
            print(f"  [warn] {len(unreachable)} target(s) failed the IK "
                  f"reachability check: {', '.join(unreachable)}")
        else:
            print("  All 20 targets passed the IK reachability check.")
    else:
        print("  Skipped reachability check (robot not yet in the station).")

    # --- Save ---------------------------------------------------------------
    out_path = os.path.abspath(args.out)
    RDK.Save(out_path)
    RDK.Render(True)
    print(f"\nStation saved: {out_path}")
    print("Ready for: python extract_motion_times.py")


if __name__ == "__main__":
    main()
    # The robodk API keeps a background socket thread to RoboDK alive
    # that is not a daemon thread, so a plain script end can hang here
    # forever instead of returning to the shell prompt. Force the
    # process to exit now that our own work is done.
    import os
    os._exit(0)
