"""Create a separate grasp asset with finger friction; never overwrite Reach's USD."""

import json
from pathlib import Path

from pxr import Usd, UsdPhysics, UsdShade

root = Path(__file__).resolve().parents[1]
source = root / "src/piper_reach/assets/data/piper/piper.usdc"
destination = source.with_name("piper_pick.usdc")
stage = Usd.Stage.Open(Usd.Stage.Open(str(source)).Flatten())
material = UsdShade.Material.Define(stage, "/piper/Materials/FingerContact")
api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
api.CreateStaticFrictionAttr(1.0)
api.CreateDynamicFrictionAttr(1.0)
api.CreateRestitutionAttr(0.0)
bound = []
for prim in stage.Traverse():
    if prim.HasAPI(UsdPhysics.CollisionAPI) and any(x in str(prim.GetPath()) for x in ("/link7/", "/link8/")):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
        bound.append(str(prim.GetPath()))
assert len(bound) == 2
stage.GetRootLayer().Export(str(destination))
(root / "evidence/pickplace/asset-preparation.json").write_text(
    json.dumps(
        {
            "input": str(source),
            "output": str(destination),
            "finger_friction": 1.0,
            "finger_colliders": bound,
            "geometry": "Original individual finger convex hulls; separate fingers, no grasp attachment",
        },
        indent=2,
    ),
    encoding="utf-8",
)
print(destination)
