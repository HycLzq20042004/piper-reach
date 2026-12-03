"""Read-only geometry and full-pose IK audit of the copied model."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

root = Path(__file__).resolve().parents[1]
stage = Usd.Stage.Open(str(root / "src/piper_reach/assets/data/piper/piper.usdc"))
for p in stage.Traverse():
    if p.HasAPI(UsdPhysics.CollisionAPI) and any(x in str(p.GetPath()) for x in ("link7", "link8")):
        a = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get())
        print(str(p.GetPath()), "bounds", a.min(0).tolist(), a.max(0).tolist())
        for lo, hi in [(-0.01, 0.01), (-0.04, -0.02), (-0.08, -0.06), (-0.12, -0.10)]:
            b = a[(a[:, 1] >= lo) & (a[:, 1] <= hi)]
            if len(b):
                print("slice y", lo, hi, b.min(0).tolist(), b.max(0).tolist())
urdf = ET.parse(root / "assets/piper/piper_description/urdf/piper_description.urdf").getroot()
joints = [urdf.find(f"joint[@name='joint{i}']") for i in range(1, 7)]


def fk(q):
    t = np.eye(4)
    for angle, j in zip(q, joints, strict=True):
        o = j.find("origin")
        f = np.eye(4)
        f[:3, :3] = Rotation.from_euler("xyz", np.fromstring(o.get("rpy"), sep=" ")).as_matrix()
        f[:3, 3] = np.fromstring(o.get("xyz"), sep=" ")
        m = np.eye(4)
        m[:3, :3] = Rotation.from_rotvec(np.fromstring(j.find("axis").get("xyz"), sep=" ") * angle).as_matrix()
        t = t @ f @ m
    return t[:3, 3] + t[:3, :3] @ np.array([0, 0, 0.12]), Rotation.from_matrix(t[:3, :3])


desired = Rotation.from_euler("xyz", [0, np.pi, 0])
lo = [float(j.find("limit").get("lower")) + 0.02 for j in joints]
hi = [float(j.find("limit").get("upper")) - 0.02 for j in joints]
report = []
for pos in [
    [0.30, -0.10, 0.18],
    [0.30, -0.10, 0.025],
    [0.30, 0.12, 0.18],
    [0.30, 0.12, 0.12],
    [0.28, -0.10, 0.025],
    [0.32, -0.10, 0.025],
]:

    def err(q, pos=pos):
        p, r = fk(q)
        return np.r_[p - pos, (desired * r.inv()).as_rotvec() * 0.2]

    s = least_squares(err, [0, 1.5, -1.3, 0, 1.0, 0], bounds=(lo, hi), max_nfev=200)
    report.append({"target": pos, "q": s.x.tolist(), "error": err(s.x).tolist()})
print(json.dumps(report, indent=2))
(root / "evidence/pickplace/geometry-ik.json").write_text(json.dumps(report, indent=2))

