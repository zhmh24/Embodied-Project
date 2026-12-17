"""Synthetic camera controls for field measurement and independent validation."""
import unittest
import cv2
import numpy as np
from track1.front_checks import verify, rectify_clicks
from track1.real_front import profile


class FrontChecks(unittest.TestCase):
    def setUp(self):
        self.cfg = profile("stack")
        self.k = np.array(self.cfg["front_K"])
        self.ex = np.array(self.cfg["front_from_base"])
        self.fit = self.cfg.copy()
        xyz = np.array([[x,y,0.] for x in (.15,.30) for y in (.02,.18,.34)])
        uv = self.raw(xyz)
        self.fit["table_points"] = np.c_[xyz[:,:2],rectify_clicks(uv,self.k,self.cfg["front_dist"])]
        probes = np.array([[.18,.04,0.],[.24,.31,.03],[.29,.17,.015]])
        self.checks = np.c_[probes,self.raw(probes)]

    def raw(self, xyz):
        return cv2.projectPoints(xyz,cv2.Rodrigues(self.ex[:,:3])[0],self.ex[:,3],
                                 self.k,np.array(self.cfg["front_dist"]))[0][:,0,:]

    def test_known_positions_and_offset(self):
        np.testing.assert_allclose(verify(self.cfg,self.fit,self.checks),0,atol=1e-5)
        self.checks[0,0] += .006
        self.assertAlmostEqual(verify(self.cfg,self.fit,self.checks)[0],6,places=4)

    def test_reused_mark(self):
        self.checks[0,:2] = self.fit["table_points"][0,:2]
        with self.assertRaisesRegex(ValueError,"independent"):
            verify(self.cfg,self.fit,self.checks)

    def test_bad_pixels_and_mismatched_fit(self):
        self.checks[0,3] = 641
        with self.assertRaisesRegex(ValueError,"640x480"):
            verify(self.cfg,self.fit,self.checks)
        self.fit["table_points"][0,2] += 5
        with self.assertRaisesRegex(ValueError,"2 px"):
            verify(self.cfg,self.fit,self.checks)

    def test_lens_roundtrip_at_edge(self):
        xyz = np.array([[.323,.41,0.]])
        h = (xyz @ self.ex[:,:3].T+self.ex[:,3]) @ self.k.T
        rect = rectify_clicks(self.raw(xyz),self.k,self.cfg["front_dist"])
        np.testing.assert_allclose(rect,h[:,:2]/h[:,2:],atol=1e-6)
