"""Create a separate five-piece movable bin; preserve all previous assets."""

from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

root = Path(__file__).resolve().parents[1]
path = root / "src/piper_reach/assets/data/piper/vision_bucket.usda"
stage = Usd.Stage.CreateNew(str(path))
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
body = UsdGeom.Xform.Define(stage, "/Bucket").GetPrim()
stage.SetDefaultPrim(body)
UsdPhysics.RigidBodyAPI.Apply(body)
UsdPhysics.MassAPI.Apply(body).CreateMassAttr(1.0)
material = UsdShade.Material.Define(stage, "/Bucket/Green")
shader = UsdShade.Shader.Define(stage, "/Bucket/Green/Shader")
shader.CreateIdAttr("UsdPreviewSurface")
shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.04, 0.65, 0.10))
material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
for name, size, pos in [
    ("floor", (0.172, 0.152, 0.008), (0, 0, 0.004)),
    ("left", (0.008, 0.152, 0.06), (-0.082, 0, 0.03)),
    ("right", (0.008, 0.152, 0.06), (0.082, 0, 0.03)),
    ("front", (0.156, 0.008, 0.06), (0, -0.072, 0.03)),
    ("back", (0.156, 0.008, 0.06), (0, 0.072, 0.03)),
]:
    shape = UsdGeom.Cube.Define(stage, "/Bucket/" + name)
    shape.CreateSizeAttr(1.0)
    shape.AddTranslateOp().Set(Gf.Vec3d(*pos))
    shape.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)
stage.GetRootLayer().Save()
print(path)
