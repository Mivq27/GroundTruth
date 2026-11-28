from io import BytesIO

import mujoco
import numpy as np
from PIL import Image

from .simulation import STATE_SPEC, load_model
from .world import WorkspaceConfig

WIDTH, HEIGHT, TARGET_FPS = 1280, 720, 30


class VideoRenderer:
    """Renders detached simulation snapshots on the OpenGL context's thread."""

    def __init__(self, config: WorkspaceConfig):
        self.config = config
        self.model = load_model(config)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=HEIGHT, width=WIDTH)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.camera.fixedcamid = self.model.camera("studio").id
        self.option = mujoco.MjvOption()
        self.preset = None
        self.selected = None
        self.ready = False

    def set_config(self, config: WorkspaceConfig) -> None:
        if config != self.config:
            # Geometry changes share render assets and retain the OpenGL context.
            self.model = load_model(config)
            self.data = mujoco.MjData(self.model)
            self.config = config

    def set_view(self, view: str, zoom: int) -> None:
        if view == "isometric" and zoom == 0:
            self.camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        else:
            self.free_view(view, zoom)
        self.preset = view, zoom

    def free_view(self, view: str = "isometric", zoom: int = 0) -> None:
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        azimuth, elevation, distance = {
            "isometric": (125, -30, 2.75), "top": (90, -89.5, 2.65),
            "front": (90, -8, 2.70), "follow": (125, -30, 1.65),
        }[view]
        self.camera.azimuth = azimuth
        self.camera.elevation = elevation
        self.camera.distance = distance * 1.2 ** -zoom
        self.camera.lookat[:] = (0, 0, .24)

    def motion(self, action: str, dx: float, dy: float) -> None:
        if self.camera.type == mujoco.mjtCamera.mjCAMERA_FIXED:
            self.free_view()
        actions = {"orbit": mujoco.mjtMouse.mjMOUSE_ROTATE_V,
                   "pan": mujoco.mjtMouse.mjMOUSE_MOVE_V,
                   "zoom": mujoco.mjtMouse.mjMOUSE_ZOOM}
        mujoco.mjv_moveCamera(self.model, actions[action], dx, dy, self.camera)
        self.camera.distance = min(8, max(.35, self.camera.distance))
        self.camera.lookat[:] = np.clip(self.camera.lookat, -3, 3)

    def pick(self, x: float, y: float) -> tuple[str, tuple[float, ...]] | None:
        point = np.zeros(3)
        geom, flex, skin = (np.full(1, -1, dtype=np.int32) for _ in range(3))
        mujoco.mjv_select(self.model, self.data, self.option, WIDTH / HEIGHT, x, 1 - y,
                         self.renderer.scene, point, geom, flex, skin)
        if geom[0] < 0:
            return None
        hit = self.model.geom(int(geom[0]))
        body = self.model.body(int(hit.bodyid[0])).name
        name = body if body in ("blue_box", "fragile_object") else hit.name
        return name, tuple(float(value) for value in point)

    def focus(self) -> None:
        if self.selected is None or mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, self.selected) < 0:
            return
        if self.camera.type == mujoco.mjtCamera.mjCAMERA_FIXED:
            self.free_view()
        self.camera.lookat[:] = self.data.geom(self.selected).xpos
        self.camera.distance = min(self.camera.distance, 1.45)

    def jpeg(self, snapshot: np.ndarray, view: str = "isometric", zoom: int = 0) -> bytes:
        mujoco.mj_setState(self.model, self.data, snapshot, STATE_SPEC)
        mujoco.mj_forward(self.model, self.data)
        if self.preset != (view, zoom):
            self.set_view(view, zoom)
        if view == "follow":
            x, y, z = self.data.site("tool_center").xpos
            self.camera.lookat[:] = (x, y, max(.17, z))
        mujoco.mjv_updateScene(
            self.model, self.data, self.option, None, self.camera,
            mujoco.mjtCatBit.mjCAT_ALL, self.renderer.scene,
        )
        if self.selected is not None:
            selected = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, self.selected)
            for geom in self.renderer.scene.geoms[:self.renderer.scene.ngeom]:
                if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid == selected:
                    geom.rgba[:3] = np.maximum(geom.rgba[:3], (.65, .83, .96))
        self.ready = True
        pixels = self.renderer.render()
        with BytesIO() as image:
            Image.fromarray(pixels).save(image, format="JPEG", quality=83)
            return image.getvalue()

    def close(self) -> None:
        self.renderer.close()
