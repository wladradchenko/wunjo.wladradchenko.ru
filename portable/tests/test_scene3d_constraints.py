# SPDX-License-Identifier: GPL-3.0-only
"""Constraint math, including optional comparisons with an installed Blender."""
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import quickjs

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent / "data/scene3d"
BLENDER = os.environ.get("WUNJO_TEST_BLENDER")


class ConstraintTest(unittest.TestCase):
    def setUp(self):
        self.vm = quickjs.Context()
        for name in ("stage", "constraints"):
            self.vm.eval((RUNTIME / (name+".js")).read_text(encoding="utf-8"))
        self.vm.eval("const C=stageConstraints(0), O=[0,0,0]")

    def values(self, expression):
        return json.loads(self.vm.eval("JSON.stringify("+expression+")"))

    def close(self, result, expected, tol=1e-7):
        self.assertEqual(len(result), len(expected))
        for x, y in zip(result, expected):
            self.assertTrue(math.isclose(x, y, abs_tol=tol), (result, expected))

    @unittest.skipUnless(BLENDER, "Set WUNJO_TEST_BLENDER to the Blender executable")
    def test_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reference.json"
            subprocess.run([BLENDER, "--background", "--factory-startup", "--disable-autoexec",
                            "-t", "1", "--python-exit-code", "1", "--python",
                            str(HERE / "scene3d/constraint_reference.py"), "--", str(path)],
                           check=True, timeout=90)
            expected = json.loads(path.read_text(encoding="utf-8"))
        self.vm.eval((HERE / "scene3d/constraint_values.js").read_text(encoding="utf-8"))
        actual = self.values("constraintValues(C)")
        self.assertEqual(len(actual), 22)
        self.assertEqual(actual.keys(), expected.keys())
        for key in actual:
            with self.subTest(kind=key):
                # Blender iterates its IK solve. Wunjo uses the cosine rule.
                self.close(actual[key], expected[key], 6e-5 if key == "IK" else 6e-6)

    def test_ik_clamps_and_preserves_link_lengths(self):
        for a, b in [(2, 1), (1, 2), (.5, .5)]:
            for x in [0, .4, 1.8, 3, 5]:
                with self.subTest(a=a, b=b, x=x):
                    limb = self.values(f"C.ik(O,[{x},0,0],{{lengths:[{a},{b}],pole:[0,2,0]}})")
                    self.assertAlmostEqual(math.hypot(*limb["joint"]), a)
                    self.assertAlmostEqual(math.dist(limb["joint"], limb["end"]), b)
                    self.assertAlmostEqual(math.dist([x,0,0], limb["end"]), limb["gap"])
                    self.assertGreaterEqual(limb["joint"][1], 0)

    def test_axis_selection_and_singularities(self):
        self.close(self.values("C.copyLocation([1,2,3],[4,5,6],'XZ')"), [4, 2, 6])
        self.close(self.values("C.limitDistance(O,O,{min:2,direction:[0,-1,0]})"), [0,-2,0])
        self.close(self.values("C.floor([-1,-1,2],{normal:[1,1,0]})"), [0,0,2])
        self.close(self.values("C.transform([0,.5,2],[O,[1,1,1]],[[1,1,1],O])"), [1,.5,0])
        for expr in ("C.dampedTrack(O,O)", "C.trackTo(O,[0,1,0])", "C.lockedTrack(O,[0,1,0])",
                     "C.dampedTrack(O,[0,0,-1])", "C.stretchTo(O,O).q"):
            self.assertAlmostEqual(math.hypot(*self.values(expr)), 1)
        self.close(self.values("C.childOf([0,0,-1],{at:O,q:C.trackTo(O,[1,0,0],{forward:'-Z'})}).at"), [1,0,0])

    def test_spline_spacing_and_cycles(self):
        self.vm.eval("const line=[O,O,[4,0,0]]")
        self.close(self.values("C.clampTo([-1,0,0],line,{cyclic:true})"), [3,0,0])
        self.close(self.values("C.splineIK(line,[1,2,1],{samples:1}).map(p=>p[0])"), [0,1,3,4])
        joints = self.values("C.splineIK([O,[1,2,0],[2,0,0]],8)")
        self.close(joints[4], [1,2,0])
        self.close(joints[-1], [2,0,0])

    def test_surface_interior_edges_and_cache(self):
        self.vm.eval("""const surface={vertices:[],indices:[]}
            for(let i=0;i<30;i++) {
                surface.vertices.push([2*i,0,0],[2*i+1,0,0],[2*i,1,0])
                surface.indices.push(i*3,i*3+1,i*3+2)
            }""")
        self.close(self.values("C.shrinkwrap([42.2,.2,-3],surface,{offset:.25})"), [42.2,.2,.25])
        self.close(self.values("C.shrinkwrap([-2,-2,1],surface)"), [0,0,0])
        self.close(self.values("C.shrinkwrap([4,1,0],{vertices:[O,[1,0,0]],indices:[0,1,1]})"), [1,0,0])

    def test_surface_large_grid_within_bake_limits(self):
        self.vm.set_memory_limit(64*1024*1024)
        self.vm.set_time_limit(2)
        self.vm.eval("""const grid={vertices:[],indices:[]}, size=200
            for(let y=0;y<size;y++) for(let x=0;x<size;x++) {
                const k=grid.vertices.push([x,y,0])-1
                if(x&&y) grid.indices.push(k,k-1,k-size,k-1,k-size-1,k-size)
            }""")
        self.close(self.values("C.shrinkwrap([118.3,177.4,1],grid)"), [118.3,177.4,0])
        self.close(self.values("C.shrinkwrap([-4,10.5,1],grid)"), [0,10.5,0])

    def test_attachment_schedule_and_release(self):
        self.vm.eval("C.attach('key',[1,0,0],[[0,O],[1,null]]); C.attach('other',O,[[2,O]])")
        self.vm.eval("stageConstraints(1).attach('key',O,[[0,[2,0,0]],[1,null]]).at[0]=99")
        self.close(self.values("stageConstraints(2).attach('key',O,[[0,O],[1,null]]).at"), [3,0,0])
        with self.assertRaisesRegex(quickjs.JSException, "schedule fixed"):
            self.vm.eval("stageConstraints(1).attach('other',O,[[3,O]])")

    def test_invalid_inputs(self):
        for expr in ("C.limitDistance(O,O,{min:3,max:1})", "C.ik(O,O,{lengths:[0,1]})",
                     "C.splineIK([O,O],2)", "C.trackTo(O,[1,0,0],{up:'Z'})",
                     "C.shrinkwrap(O,{vertices:[O],indices:[0,1,2]})",
                     "C.attach('k',O,[[2,O],[1,null]])", "C.childOf(O,{at:O,scale:O})",
                     "C.limitLocation(O,[2],[1])", "C.maintainVolume(O)"):
            with self.subTest(expr=expr), self.assertRaises(quickjs.JSException):
                self.vm.eval(expr)


if __name__ == "__main__":
    unittest.main()
