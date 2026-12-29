import unittest
import numpy as np
import mujoco as mj
from robot import HOME, Physics, Plant, LIM
from inference import acquire, fit
from feedback import trial, task


class Study(unittest.TestCase):
    def test_mesh_parity(self):
        for shift, mass in [(False, 0.4), (True, 0.85)]:
            a, b = Physics(mass, shift), Physics(mass, shift, True)
            q = HOME + 0.13
            for x, y in zip(a.terms(q, HOME), b.terms(q, HOME)):
                np.testing.assert_allclose(x, y, atol=1e-10)
            np.testing.assert_allclose(a.tcp(q), b.d.site("tcp").xpos, atol=1e-10)
            self.assertGreater(np.linalg.eigvalsh(a.M).min(), 0)

    def test_jacobian(self):
        p = Physics(0.4)
        p.terms(HOME, HOME * 0)
        jac = np.empty((3, 7))
        mj.mj_jacSite(p.m, p.d, jac, None, p.m.site("tcp").id)
        h = 1e-6
        fd = np.array(
            [(p.tcp(HOME + v) - p.tcp(HOME - v)) / (2 * h) for v in h * np.eye(7)]
        ).T
        np.testing.assert_allclose(jac, fd, atol=1e-8)

    def test_payload_affine(self):
        a, b, c = [Physics(x).terms(HOME, HOME) for x in [0, 1, 0.4]]
        for i in range(2):
            np.testing.assert_allclose(0.6 * a[i] + 0.4 * b[i], c[i], atol=1e-10)

    def test_fit_without_truth(self):
        data = [acquire(seed, False) for seed in range(2)]
        m = fit([{"u": d["u"], "y": d["y"]} for d in data])
        self.assertEqual(m["rank"], 15)
        self.assertLess(abs(m["p"][0] - 0.4), 0.08)
        _, d = trial(8000, True, "LQI", m)
        np.testing.assert_equal(d["ref"], task(8000)[0])
        self.assertTrue((abs(d["u"]) <= LIM).all())

    def test_invalid(self):
        arm = Plant(False, HOME, HOME * 0)
        with self.assertRaises(ValueError):
            arm.step(np.zeros(6))
        with self.assertRaises(ValueError):
            arm.set(HOME, HOME[:3])
