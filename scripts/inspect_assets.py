"""Inspect the copied PiPER USD and URDF without touching the source project."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

from pxr import Usd, UsdGeom, UsdPhysics

root = Path(__file__).resolve().parents[1]
usd_path = root / "assets/piper/physics/piper_physics.usd"
stage = Usd.Stage.Open(str(usd_path))
report = {
    "usd": str(usd_path),
    "default_prim": str(stage.GetDefaultPrim().GetPath()),
    "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
    "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
    "layers": [layer.identifier for layer in stage.GetUsedLayers()],
    "articulations": [],
    "bodies": [],
    "joints": [],
    "colliders": [],
}
for prim in stage.Traverse():
    if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        report["articulations"].append(str(prim.GetPath()))
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        mass = UsdPhysics.MassAPI(prim)
        report["bodies"].append({"path": str(prim.GetPath()), "mass": mass.GetMassAttr().Get()})
    if prim.IsA(UsdPhysics.Joint):
        joint = UsdPhysics.Joint(prim)
        report["joints"].append(
            {
                "path": str(prim.GetPath()),
                "type": prim.GetTypeName(),
                "body0": [str(p) for p in joint.GetBody0Rel().GetTargets()],
                "body1": [str(p) for p in joint.GetBody1Rel().GetTargets()],
                "attributes": {a.GetName(): str(a.Get()) for a in prim.GetAttributes() if a.HasAuthoredValueOpinion()},
            }
        )
    if prim.HasAPI(UsdPhysics.CollisionAPI):
        report["colliders"].append(
            {
                "path": str(prim.GetPath()),
                "approximation": str(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()),
            }
        )
robot = ET.parse(root / "assets/piper/piper_description/urdf/piper_description.urdf").getroot()
report["urdf_joints"] = [
    {
        "name": j.get("name"),
        "type": j.get("type"),
        "parent": j.find("parent").attrib,
        "child": j.find("child").attrib,
        "limit": j.find("limit").attrib if j.find("limit") is not None else None,
    }
    for j in robot.findall("joint")
]
(root / "evidence/asset-inspection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps({key: value for key, value in report.items() if key != "joints"}, indent=2))
for joint in report["joints"]:
    print(joint["path"], joint["type"], joint["body0"], joint["body1"])
    print(
        {
            k: v
            for k, v in joint["attributes"].items()
            if any(token in k.lower() for token in ["limit", "stiffness", "damping", "targetposition", "maxforce"])
        }
    )
