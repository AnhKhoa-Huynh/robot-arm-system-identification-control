"""Menagerie adaptation at load time. SI units throughout."""

from pathlib import Path
import xml.etree.ElementTree as ET
from functools import lru_cache
import numpy as np
import mujoco as mj

DT = 0.01
LIM = np.array([87.0] * 4 + [12.0] * 3)
HOME = np.array([0, -0.42, 0, -2.0, 0, 1.65, 0.78])
SIG = np.array([0.003, 0.025])
NOM = np.r_[0.1, np.ones(7), np.zeros(7)]


@lru_cache
def model(mass: float, shift=False, visual=False):
    path = Path(__file__).resolve().parent / "panda"
    root = ET.parse(path / "panda.xml").getroot()
    root.find("compiler").set("meshdir", str(path / "assets"))
    for tag in ["tendon", "equality", "actuator", "keyframe"]:
        root.remove(root.find(tag))
    root.find('.//default[@class="panda"]/joint').set("damping", "0")
    world = root.find("worldbody")
    for sign, name in zip([1, -1], ["left_finger", "right_finger"]):
        b = world.find(f'.//body[@name="{name}"]')
        b.remove(b.find("joint"))
        b.set("pos", f"0 {sign * 0.028} .0584")
    hand = world.find('.//body[@name="hand"]')
    ET.SubElement(hand, "site", name="tcp", pos="0 0 .105", size=".004", rgba="0 1 1 1")
    if mass:
        load = ET.SubElement(hand, "body", name="payload", pos="0 0 .105")
        ET.SubElement(
            load, "geom", type="sphere", size=".027", mass=str(mass), rgba="1 .49 .08 1"
        )
    act = ET.SubElement(root, "actuator")
    for i, t in enumerate(LIM):
        ET.SubElement(act, "motor", joint=f"joint{i + 1}", ctrlrange=f"{-t} {t}")
    opt = root.find("option")
    opt.set("timestep", ".002")
    ET.SubElement(opt, "flag", contact="disable")
    if shift:
        inertia = world.find('.//body[@name="link5"]/inertial')
        for attr in ["mass", "fullinertia", "diaginertia"]:
            if attr in inertia.attrib:
                inertia.set(
                    attr,
                    " ".join(str(float(s) * 1.12) for s in inertia.get(attr).split()),
                )
    if not visual:
        for b in world.iter("body"):
            for g in b.findall("geom"):
                if b.get("name") != "payload":
                    b.remove(g)
        root.remove(root.find("asset"))
    else:
        asset = root.find("asset")
        ET.SubElement(
            asset,
            "texture",
            name="tiles",
            type="2d",
            builtin="checker",
            rgb1=".81 .83 .84",
            rgb2=".83 .85 .86",
            width="512",
            height="512",
        )
        ET.SubElement(
            asset,
            "material",
            name="floor",
            texture="tiles",
            texrepeat="4 4",
            reflectance="0",
        )
        ET.SubElement(
            world,
            "geom",
            type="plane",
            size="0 0 .1",
            material="floor",
            pos="0 0 -.003",
        )
        ET.SubElement(
            world,
            "light",
            pos="1 -1 2",
            directional="true",
            dir="-.5 .5 -1",
            diffuse=".23 .23 .23",
            ambient=".32 .32 .32",
        )
        vis = ET.SubElement(root, "visual")
        ET.SubElement(vis, "global", offwidth="1280", offheight="800")
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Physics:
    def __init__(self, mass, shift=False, visual=False):
        self.m = model(float(mass), shift, visual)
        self.d = mj.MjData(self.m)
        self.M = np.empty((7, 7))
        assert self.m.nv == self.m.nu == 7

    def set(self, q, v):
        if np.shape(q) != (7,) or np.shape(v) != (7,):
            raise ValueError("expected seven angles and rates")
        self.d.qpos[:] = q
        self.d.qvel[:] = v

    def terms(self, q, v):
        self.set(q, v)
        mj.mj_fwdPosition(self.m, self.d)
        mj.mj_fwdVelocity(self.m, self.d)
        mj.mj_fullM(self.m, self.M, self.d.qM)
        return self.M.copy(), self.d.qfrc_bias.copy()

    def tcp(self, q):
        self.d.qpos[:] = q
        mj.mj_kinematics(self.m, self.d)
        mj.mj_camlight(self.m, self.d)
        # Site position follows the fixed hand frame.
        return (
            self.d.body("hand").xpos
            + self.d.body("hand").xmat.reshape(3, 3)[:, 2] * 0.105
        )


class Plant(Physics):
    def __init__(self, shift, q, v, visual=False):
        super().__init__(0.85 if shift else 0.4, shift, visual)
        self.set(q, v)
        self.drag = np.array([1.5, 1.25, 1.4, 1.15, 0.72, 0.66, 0.58]) * (
            1.35 if shift else 1
        )
        self.dry = np.array([0.45, 0.5, 0.38, 0.36, 0.2, 0.18, 0.14]) * (
            1.25 if shift else 1
        )

    def step(self, u, pulse=0):
        if np.shape(u) != (7,) or not np.isfinite(u).all():
            raise ValueError("invalid torque")
        self.d.ctrl[:] = np.clip(u, -LIM, LIM)
        for _ in range(5):
            v = self.d.qvel
            self.d.qfrc_applied[:] = (
                pulse
                - self.drag * v
                - self.dry * np.tanh(v / 0.07) * (1 + 0.6 * np.exp(-((v / 0.19) ** 2)))
            )
            mj.mj_step(self.m, self.d)
        return np.stack([self.d.qpos, self.d.qvel])
