"""Regenerate the dual-ball shared box from its configured outer dimensions."""

from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from piper_reach.tasks.dual_ball.control import BOX_SIZE

path = Path(__file__).resolve().parents[1] / "src/piper_reach/assets/data/piper/dual_ball_box.usda"
stage = Usd.Stage.CreateNew(str(path))
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
body = UsdGeom.Xform.Define(stage, "/SharedBox").GetPrim()
stage.SetDefaultPrim(body)
UsdPhysics.RigidBodyAPI.Apply(body)
UsdPhysics.MassAPI.Apply(body).CreateMassAttr(1.5)
material = UsdShade.Material.Define(stage, "/SharedBox/Green")
shader = UsdShade.Shader.Define(stage, "/SharedBox/Green/Shader")
shader.CreateIdAttr("UsdPreviewSurface")
shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.04, 0.65, 0.10))
material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
x, y, h = BOX_SIZE
t = 0.008
for name, size, pos in [
    ("Floor", (x, y, t), (0, 0, t / 2)),
    ("Left", (t, y, h), (-(x - t) / 2, 0, h / 2)),
    ("Right", (t, y, h), ((x - t) / 2, 0, h / 2)),
    ("Front", (x - 2 * t, t, h), (0, -(y - t) / 2, h / 2)),
    ("Back", (x - 2 * t, t, h), (0, (y - t) / 2, h / 2)),
]:
    cube = UsdGeom.Cube.Define(stage, "/SharedBox/" + name)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*pos))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
stage.GetRootLayer().Save()
print(path)
