"""Place a USD camera with a look-at (Isaac Sim 6 dropped omni.isaac.core.utils.viewports)."""


def set_camera_view(eye, target, camera_prim_path):
    import omni.usd
    from pxr import Gf, UsdGeom

    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(camera_prim_path)
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target)), Gf.Vec3d(0, 0, 1))
    xform = UsdGeom.Xformable(prim)
    ops = [op for op in xform.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeTransform]
    if len(ops) != 1 or len(xform.GetOrderedXformOps()) != 1:
        xform.ClearXformOpOrder()
        ops = [xform.AddTransformOp()]
    ops[0].Set(view.GetInverse())
