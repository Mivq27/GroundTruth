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

    def set_config(self, config: WorkspaceConfig) -> None:
        if config != self.config:
            # Geometry changes share render assets and retain the OpenGL context.
            self.model = load_model(config)
            self.data = mujoco.MjData(self.model)
            self.config = config

    def jpeg(self, snapshot: np.ndarray) -> bytes:
        mujoco.mj_setState(self.model, self.data, snapshot, STATE_SPEC)
        mujoco.mj_forward(self.model, self.data)
        mujoco.mjv_updateScene(
            self.model, self.data, self.option, None, self.camera,
            mujoco.mjtCatBit.mjCAT_ALL, self.renderer.scene,
        )
        pixels = self.renderer.render()
        with BytesIO() as image:
            Image.fromarray(pixels).save(image, format="JPEG", quality=83)
            return image.getvalue()

    def close(self) -> None:
        self.renderer.close()
