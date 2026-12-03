"""Create a self-contained training USD from the project's copied PiPER asset."""

import json
from pathlib import Path

from pxr import Usd, UsdGeom, UsdPhysics

root = Path(__file__).resolve().parents[1]
source = root / "assets/piper/physics/piper_physics.usd"
destination = root / "src/piper_reach/assets/data/piper/piper.usdc"
destination.parent.mkdir(parents=True, exist_ok=True)
stage = Usd.Stage.Open(str(source))
stage = Usd.Stage.Open(stage.Flatten())
# Author the training copy's instance contents without changing the source layers.
for prim in list(stage.Traverse()):
    if prim.IsInstance():
        prim.SetInstanceable(False)
colliders = []
for prim in list(stage.Traverse()):
    if prim.HasAPI(UsdPhysics.CollisionAPI):
        shapes = [prim] if prim.IsA(UsdGeom.Gprim) else [p for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh)]
        if not prim.IsA(UsdGeom.Gprim):
            # Newton requires the collision APIs on geometry rather than Xform groups.
            prim.RemoveAPI(UsdPhysics.CollisionAPI)
            prim.RemoveAPI(UsdPhysics.MeshCollisionAPI)
        for shape in shapes:
            UsdPhysics.CollisionAPI.Apply(shape).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(shape).CreateApproximationAttr("convexHull")
            colliders.append(str(shape.GetPath()))
colliders = sorted(set(colliders))
assert len(colliders) == 10, f"Expected ten link collision meshes, found {len(colliders)}"
stage.GetRootLayer().Export(str(destination))
report = {
    "input": str(source),
    "output": str(destination),
    "source_units": "meters, kilograms, radians (USD angular limits use degrees)",
    "geometry_and_inertia": "Preserved from the copied USD",
    "collision_change": "One conservative convex hull per link instead of convex decomposition",
    "collision_api_adaptation": "Collision APIs moved from Xform groups to their Mesh children for Newton",
    "colliders": colliders,
    "tcp": {"body": "gripper_base", "offset_m": [0.0, 0.0, 0.12]},
}
(root / "evidence/asset-preparation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
