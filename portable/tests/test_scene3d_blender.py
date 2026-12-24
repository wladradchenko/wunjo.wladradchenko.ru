# SPDX-License-Identifier: GPL-3.0-only
"""Optional parity test. Set WUNJO_TEST_BLENDER to the Blender 5.3 executable."""
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

BLENDER = os.environ.get("WUNJO_TEST_BLENDER")
HERE = Path(__file__).resolve().parent


@unittest.skipUnless(BLENDER, "Optional reference comparison with Blender 5.3")
class BlenderReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import quickjs

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "values.json"
            subprocess.run([BLENDER, "--background", "--factory-startup", "--disable-autoexec",
                            "-t", "1", "--python-exit-code", "1", "--python",
                            str(HERE / "scene3d/blender_reference.py"), "--", str(output)],
                           check=True, timeout=90)
            cls.ref = json.loads(output.read_text(encoding="utf-8"))
        cls.vm = quickjs.Context()
        for module in ("stage", "motion", "math", "fcurve"):
            cls.vm.eval((HERE.parent / "data/scene3d" / (module + ".js")).read_text(encoding="utf-8"))
        cls.vm.eval("const {math,vector}=stageMath")

    def check_values(self, expected, expression):
        actual = json.loads(self.vm.eval("JSON.stringify(" + expression + ")"))
        if not isinstance(expected, list):
            expected, actual = [expected], [actual]
        self.assertEqual(len(expected), len(actual))
        for i, (a, b) in enumerate(zip(expected, actual)):
            self.assertTrue(math.isclose(a, b, abs_tol=3e-6, rel_tol=2e-6), (i, a, b))

    def test_math_nodes(self):
        for row in self.ref["nodes"]:
            a, b, c, scale = row["args"]
            self.assertEqual(len(row["out"]), 71)
            for name, expected in row["out"].items():
                with self.subTest(node=name, inputs=row["args"]):
                    family, op = name.split("_", 1)
                    if family == "math":
                        args = [a[0], b[0], c[0]]
                    elif op == "SCALE":
                        args = [a, scale]
                    elif op == "REFRACT":
                        args = [a, b, scale]
                    else:
                        args = [a, b, c]
                    self.check_values(expected, f'{family}("{op}",...{json.dumps(args)})')

    def test_modifiers(self):
        frames = json.dumps(self.ref["frames"])
        self.assertEqual(len(self.ref["mods"]), 8)
        for mod in self.ref["mods"]:
            with self.subTest(modifier=mod["settings"]["type"]):
                stack = json.dumps([mod["settings"]])
                self.check_values(mod["out"], f'{frames}.map(t=>stageFCurve([[0,1],[4,3],[9,-1]],t,{stack}))')

    def test_interpolation(self):
        self.assertEqual(len(self.ref["ease"]), 13)
        for mode, samples in self.ref["ease"].items():
            for direction, expected in samples.items():
                with self.subTest(mode=mode, direction=direction):
                    self.check_values(expected, f'Array.from({{length:101}},(_,i)=>stageMotion.ease(i/100,"{mode.lower()}","{direction}"))')


if __name__ == "__main__":
    unittest.main()
