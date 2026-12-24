# SPDX-License-Identifier: GPL-3.0-only
"""Run with the quickjs-ng environment used by data/scene3d/build.py."""
from contextlib import redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
import re
import runpy
import struct
import tempfile
import unittest
import uuid


RUNTIME = Path(__file__).resolve().parents[1] / "data" / "scene3d"


class SceneTest(unittest.TestCase):
    def setUp(self):
        self.build = runpy.run_path(str(RUNTIME / "build.py"))["build"]
        self.spec = dict(id=uuid.uuid4().hex, frames=75, fps=25, aspect=16/9,
                         source=(RUNTIME / "example.js").read_text(encoding="utf-8"))

    def bake(self, **changes):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.glb"
            with redirect_stdout(StringIO()):
                meta = self.build({**self.spec, **changes}, path)
            glb = path.read_bytes()
        magic, version, length, size = struct.unpack_from("<4sIII", glb)
        self.assertEqual((magic, version, length), (b"glTF", 2, len(glb)))
        self.binary = glb[28+size:]
        return meta, json.loads(glb[20:20+size])

    def test_guide_snippets_bake_without_reach_warnings(self):
        pages = [RUNTIME / "guide.md", *sorted((RUNTIME / "guides").glob("*.md"))]
        for page in pages:
            examples = re.findall(r"```js\n(.*?)\n```", page.read_text(encoding="utf-8"), re.S)
            self.assertTrue(examples, page.name)
            for source in examples:
                with self.subTest(page=page.name):
                    meta, doc = self.bake(source=source, frames=24, aspect=9/16)
                    self.assertTrue(meta["objects"])
                    self.assertEqual(meta["reach_warnings"], [])
                    self.assertEqual(len(doc["cameras"]), 1)
                    self.assertTrue(doc["animations"])

    def test_actor_selection_and_animation(self):
        meta, doc = self.bake()
        red = uuid.uuid5(uuid.UUID(self.spec["id"]), "red").hex
        self.assertGreater(meta["owners"].count(red), 1)
        self.assertEqual(meta["objects"][red], dict(key="red", name="Red boxer"))
        self.assertEqual(len(meta["owners"]), sum("mesh" in n for n in doc["nodes"]))
        camera = next(i for i, n in enumerate(doc["nodes"]) if "camera" in n)
        anim = doc["animations"][0]
        self.assertTrue(any(c["target"]["node"] == camera for c in anim["channels"]))
        self.assertEqual(doc["accessors"][anim["samplers"][0]["input"]]["count"], 75)

    def translations(self, doc, frames):
        nodes = doc["nodes"]
        tracks = {n["extras"]["id"]: [n["translation"]] * frames for n in nodes}
        animation = doc["animations"][0]
        for channel in animation["channels"]:
            target = channel["target"]
            if target["path"] != "translation":
                continue
            key = nodes[target["node"]]["extras"]["id"]
            sampler = animation["samplers"][channel["sampler"]]
            accessor = doc["accessors"][sampler["output"]]
            view = doc["bufferViews"][accessor["bufferView"]]
            start = view["byteOffset"]
            tracks[key] = list(struct.iter_unpack("<3f", self.binary[start:start+view["byteLength"]]))

        return tracks

    def test_robot_handoff(self):
        source = (Path(__file__).parent / "scene3d/handoff.js").read_text(encoding="utf-8")
        meta, doc = self.bake(source=source, frames=101)
        self.assertFalse(meta["reach_warnings"])
        poses = self.translations(doc, 101)
        ball = poses["ball"]
        for frame, expected in [(0,(-1,.66,0)), (50,(0,1.46,0)), (100,(1,.66,0))]:
            self.assertLess(math.dist(ball[frame], expected), 1e-6)
        for key, side, start, end in [("pickup",-1,16,50), ("delivery",1,50,84)]:
            for frame, center in enumerate(ball):
                base, joint, wrist = (poses[key+"hinge"+str(i)][frame] for i in range(3))
                self.assertAlmostEqual(math.dist(base,joint), 1.24, places=5)
                self.assertAlmostEqual(math.dist(joint,wrist), 1.12, places=5)
                self.assertGreater(math.dist(center,wrist), .245+.117)
                x, y, z = poses[key+"pad"][frame]
                gap = math.dist(center, (x-side*.155/2, y, z))-.245
                self.assertGreaterEqual(gap, -1e-6)
                if start<=frame<=end:
                    self.assertAlmostEqual(gap, 0, places=5)

    def test_attachment_handoff_preserves_world_pose_in_glb(self):
        source = """function scene({constraints:C,frame,group,box}) {
            const a={at:[frame,0,0],rotation:[0,0,90*(frame-1)]}
            const s=frame<3?1:frame-2
            const b={at:[0,frame,0],rotation:[0,0,90],scale:[s,s,s]}
            const p=C.attach('gift',[2,0,0],[[1,a],[3,b],[5,null]])
            group('gift',p.at,p)
            box('parcel',[0,0,0],[.2,.2,.2],'#fab000',{parent:'gift'})
        }"""
        _, doc = self.bake(source=source, frames=7)
        points = self.translations(doc, 7)["gift"]
        for p, expected in zip(points, [(2,0,0),(2,0,0),(2,1,0),(2,0,0),(4,-2,0),(6,-4,0),(6,-4,0)]):
            self.assertLess(math.dist(p, expected), 1e-6)
        self.assertEqual(len(points), 7)
        self.assertEqual(doc["nodes"][0]["children"], [1])
        animation = doc["animations"][0]
        def track(prop, size):
            channel = next(c for c in animation["channels"] if c["target"] == {"node":0,"path":prop})
            idx = animation["samplers"][channel["sampler"]]["output"]
            view = doc["bufferViews"][doc["accessors"][idx]["bufferView"]]
            start = view["byteOffset"]
            return list(struct.iter_unpack(f"<{size}f", self.binary[start:start+view["byteLength"]]))
        self.assertEqual([s[0] for s in track("scale",3)], [1,1,1,1,2,3,3])
        for (_, _, z, w), deg in zip(track("rotation",4), [0,0,90,180,180,180,180]):
            self.assertAlmostEqual(abs(z*math.sin(math.radians(deg/2))+w*math.cos(math.radians(deg/2))),1)
        with self.assertRaisesRegex(Exception, "once per frame"):
            self.bake(source=source.replace("group('gift'", "C.attach('gift',[0,0,0],[]); group('gift'"), frames=7)

    def test_camera_tracking_and_composition(self):
        # Resolve a moving child in a scaled, rotated group. Keep the child
        # on the left third of the image while changing the focal length.
        source = """function scene({group,sphere,shot,frame,t}) {
            group('root',[t,0,0],{rotation:[0,90,0],scale:[2,2,2]})
            sphere('child',[1,.5,0],[.2,.2,.2],'#ff8025',{parent:'root'})
            shot('child',{offset:[0,0,5],screen:[1/3,.4],fov:40+frame})
        }"""
        for aspect in (16/9, 9/16):
            meta, doc = self.bake(source=source, aspect=aspect, frames=11)
            self.assertNotIn("camera_warnings", meta)
            self.assertEqual(meta["verticalFov"], list(range(40, 51)))
            self.assertAlmostEqual(doc["cameras"][0]["perspective"]["yfov"], math.radians(40))
            for i, (x, y, z) in enumerate(self.translations(doc, 11)["$camera"]):
                height = (z+2)*math.tan(math.radians(40+i)/2)
                self.assertAlmostEqual(.5+(i/10-x)/(2*aspect*height), 1/3, places=5)
                self.assertAlmostEqual(.5-(1-y)/(2*height), .4, places=5)

    def test_camera_fit_accounts_for_depth_roll_and_aspect(self):
        source = """function scene({shot,sphere,aspect,t}) {
            const subjects=[[-1,0,.2],[1,1,-.4],[0,1.2,.7]]
            subjects.forEach((p,i)=>sphere('p'+i,p,[.6,.6,.6],'#ea7631'))
            shot(['p0','p1','p2'],{orbit:[100*t-50,16,1],roll:24,margin:.1,screen:[.37,.47]})
        }"""
        for aspect in (16/9, 9/16):
            meta, doc = self.bake(source=source, aspect=aspect, frames=31)
            self.assertNotIn("camera_warnings", meta)
            positions = self.translations(doc, 31)["$camera"]
            anim = doc["animations"][0]
            channel = next(c for c in anim["channels"] if c["target"]["path"] == "rotation")
            sampler = anim["samplers"][channel["sampler"]]
            view = doc["bufferViews"][doc["accessors"][sampler["output"]]["bufferView"]]
            for i, eye in enumerate(positions):
                x, y, z, w = struct.unpack_from("<4f", self.binary, view["byteOffset"]+16*i)
                # Project bounding spheres from the actual GLB transform.
                right = (1-2*(y*y+z*z), 2*(x*y+z*w), 2*(x*z-y*w))
                up = (2*(x*y-z*w), 1-2*(x*x+z*z), 2*(y*z+x*w))
                front = (-2*(x*z+y*w), -2*(y*z-x*w), 2*(x*x+y*y)-1)
                for point in [(-1,0,.2), (1,1,-.4), (0,1.2,.7)]:
                    def project(axis):
                        return sum(a*(p-e) for a,p,e in zip(axis,point,eye))
                    for axis, ratio in ((right,aspect), (up,1)):
                        slope = .8*ratio*math.tan(math.radians(22.5))
                        self.assertGreaterEqual(project(front)*slope-abs(project(axis)),
                                                .3*math.hypot(1,slope)-1e-5)

    def test_camera_warnings_and_lag(self):
        source = """function scene({sphere,shot,frame}) {
            sphere('wall',[0,0,2],[1,1,1],'#aa8844')
            shot([[0,0,0],{at:[5,0,0],name:'outer'}],
                 {target:[0,0,0],fit:false,blockers:['wall']})
        }"""
        meta, _ = self.bake(source=source, frames=8)
        blocked, cropped = meta["camera_warnings"]
        self.assertEqual((blocked["reason"],blocked["by"],blocked["count"]), ("blocked","wall",8))
        self.assertEqual((cropped["subject"],cropped["reason"]), ("outer","outside_margin"))
        moving = """function scene({sphere,shot,frame}) {
            sphere('dot',[frame?1:0,0,0],[.2,.2,.2],'#aa8844')
            shot('dot',{lag:.5,handheld:0})
        }"""
        for fps in (24,30):
            _, doc = self.bake(source=moving, fps=fps, frames=fps+1)
            path = self.translations(doc, fps+1)["$camera"]
            self.assertAlmostEqual(path[fps//2][0], .5)
            self.assertAlmostEqual(path[-1][0], .75)
        drift = moving.replace('handheld:0','handheld:.01')
        _, doc = self.bake(source=drift, frames=12)
        first = self.translations(doc,12)["$camera"]
        _, doc = self.bake(source=drift, frames=12)
        self.assertEqual(first, self.translations(doc,12)["$camera"])
        self.assertGreater(max(abs(p[1]) for p in first), .001)

    def test_camera_cuts(self):
        source = (Path(__file__).parent / "scene3d" / "cuts.js").read_text(encoding="utf-8")
        meta, doc = self.bake(source=source, frames=9)
        self.assertNotIn("camera_warnings", meta)
        self.assertEqual(len(doc["cameras"]), 1)
        anim = doc["animations"][0]
        self.assertEqual(len(anim["channels"]), 1)
        sampler = anim["samplers"][0]
        self.assertEqual(sampler["interpolation"], "STEP")
        accessor = doc["accessors"][sampler["input"]]
        view = doc["bufferViews"][accessor["bufferView"]]
        times = struct.unpack_from(f'<{accessor["count"]}f', self.binary, view["byteOffset"])
        positions = self.translations(doc,9)["$camera"]
        for frame in range(9):
            key = min(range(len(times)), key=lambda i: abs(times[i]-frame/25))
            self.assertAlmostEqual(times[key], frame/25)
            self.assertEqual(positions[key][0], (frame//3-1)*8)
        with self.assertRaisesRegex(Exception, "Start cuts"):
            self.bake(source=source.replace("[0,'red'", "[1,'red'"), frames=9)

    def test_general_motion_helpers(self):
        source = (Path(__file__).parent / "scene3d" / "motion.js").read_text(encoding="utf-8")
        paths = {}
        for fps in (24, 30):
            frames = 3 * fps + 1
            meta, doc = self.bake(source=source, frames=frames, fps=fps)
            self.assertEqual(meta["reach_warnings"], [])
            tracks = paths[fps] = self.translations(doc, frames)
            self.assertAlmostEqual(tracks["chair"][0][0], -4)
            self.assertAlmostEqual(tracks["chair"][-1][0], 4)
            self.assertGreater(max(p[1] for p in tracks["chair"]), .75)
            # The foot mesh is centred 24 mm below the ankle target.
            self.assertAlmostEqual(min(p[1] for p in tracks["runner/leftFoot"]), .099 - .024, places=5)
            self.assertAlmostEqual(max(p[1] for p in tracks["runner/leftFoot"]), .54 - .024, places=5)
            for i in range(1, 15):
                for a, b in zip(tracks[f"slime{i-1}"], tracks[f"slime{i}"]):
                    self.assertLessEqual(math.dist(a, b), .160001)
        for key in ("runner", "runner/leftHand", "chair", "slime0", "slime14"):
            for a, b in zip(paths[24][key][::4], paths[30][key][::5]):
                self.assertLess(math.dist(a, b), 1e-5)

    def test_motion_math_and_modifier_stack(self):
        # The helper names are opt-in, so old shots may still declare their own.
        source = """const ease=1, spring=2, follow=3, inertia=4, chain=5, math=6, vector=7, fcurve=8
        function scene({frame,box,math,vector,ease,spring,inertia,follow,chain,fcurve}) {
            const near=(a,b)=>{ if(!Number.isFinite(a)||Math.abs(a-b)>1e-6) throw Error(a+' vs '+b) }
            near(spring(3,7,-1),3)
            near(spring([1,0],[3,4],.25,2,0)[0],5)
            near(spring(0,1,1/(2*Math.PI),1,1),1-2/Math.E)
            near(spring(0,1,10,2,2),1)
            near(inertia([1,2],[3,4],.5,0)[1],4)
            near(inertia(1,2,.5,2),2-1/Math.E)
            near(follow([[0,1],[1,3]],.75,.25),2)
            near(chain(s=>[s,0,0],1,3,.2,.1)[2][0],.8)
            near(ease(.5,'bezier','auto',[.1,.5,.9,.5]),.5)
            near(math('PINGPONG',1.5,1),.5)
            near(vector('PROJECT',[2,3,4],[0,2,0])[1],3)
            const keys=[[0,1],[4,5]]
            near(fcurve(keys,6.5,[{type:'CYCLES',mode_after:'MIRROR'},{type:'STEPPED',frame_step:2}]),3)
            near(fcurve(keys,3,[{type:'LIMITS',max_y:2,influence:.25}]),3.5)
            near(fcurve(keys,3,[{type:'GENERATOR',coefficients:[1,2,3],mode:'POLYNOMIAL'}]),34)
            near(fcurve(keys,3,[{type:'GENERATOR',coefficients:[1,2,3,4],mode:'POLYNOMIAL_FACTORISED'}]),65)
            box('test',[frame,0,0],[1,1,1],'#ad4321')
        }"""
        self.bake(source=source, frames=3)
        for expression, error in [("chain(s=>s,1,3,.1)", "XYZ"), ("spring(0,1,1,0)", "frequency"),
                                  ("fcurve(keys,0,[{type:'STEPPED',frame_step:0}])", "frame_step"),
                                  ("ease(.5,'unknown')", "Unknown ease")]:
            with self.subTest(expression=expression), self.assertRaisesRegex(Exception, error):
                self.bake(source=source.replace("box('test'", expression+"; box('test'"), frames=3)

    def test_solved_motion_in_exported_glb(self):
        meta, doc = self.bake()
        self.assertEqual(meta["reach_warnings"], [])
        # Sample the GLB, independent of the stage JS and its contact checks.
        tracks = self.translations(doc, 75)

        def point(name, frame):
            # Both actors face along the world X axis, with opposite yaw.
            actor = name.split("/")[0]
            x, y, z = tracks[name][frame]
            sign = 1 if actor == "red" else -1
            origin = tracks[actor][frame]
            return origin[0] + sign*z, origin[1] + y, origin[2] - sign*x

        for actor in ("red", "blue"):
            for frame in range(75):
                heights = []
                for side in ("left", "right"):
                    name = f"{actor}/{side}Foot"
                    foot = point(name, frame)
                    heights.append(foot[1])
                    previous = point(name, max(0, frame-1))
                    if max(previous[1], foot[1]) < .076:
                        self.assertLess(math.dist(previous, foot), .001)
                self.assertAlmostEqual(min(heights), .075, places=4)

        for frame in (9, 10):
            self.assertAlmostEqual(math.dist(point("red/rightHand", frame), point("blue/leftHand", frame)), .27, places=3)
        self.assertGreater(math.dist(point("blue/rightHand", 28), point("red/head", 28)), .36)
        for frame in (35, 36, 37):
            self.assertAlmostEqual(math.dist(point("red/rightHand", frame), point("blue/body", frame)), .32, delta=.01)
        for frame in (46, 47):
            self.assertAlmostEqual(math.dist(point("blue/leftHand", frame), point("red/head", frame)), .295, delta=.006)
        self.assertLess(point("red/head", 52)[0], point("red/head", 47)[0] - .45)
        self.assertGreater(tracks["$camera"][0][2] - tracks["$camera"][47][2], 1.4)

    def test_arm_swing_crosses_old_pole_without_flipping(self):
        # Move both hands through the exact direction which used to make
        # the projected pole vanish. Measure the joints in actor space.
        script = """function scene({actor,t,params}) {
            const {style,x,y,out,back}=params
            const hand=h=>[h*(x+.4*out),y-.4,-.4*back+.14*(2*t-1)]
            actor('a',[0,0,0],{style,leftHand:hand(1),rightHand:hand(-1)})
        }"""
        for style in ("plain","sport","boxer"):
            with self.subTest(style=style):
                plain = style == "plain"
                x, y, out, back, length = ((.222,1.42,.35,.5,.35) if plain
                                           else (.22,1.245,.455,.4,.366))
                params = dict(style=style,x=x,y=y,out=out,back=back)
                meta, doc = self.bake(source=script, frames=29, params=params)
                self.assertEqual(meta["reach_warnings"], [])
                tracks = self.translations(doc,29)
                for side, h in (("right",-1),("left",1)):
                    key = "a/"+side
                    shoulder = (h*x,y,0)
                    previous = None
                    for i, hand in enumerate(tracks[key+("Glove" if style=="boxer" else "Hand")]):
                        if plain:
                            elbow = tracks[key+"ArmJoint"][i]
                        else:
                            elbow = tuple(2*m-s for m,s in zip(tracks[key+"Arm"][i],shoulder))
                        expected = (h*(x+.4*out),y-.4,-.4*back+.01*(i-14))
                        self.assertLess(math.dist(hand,expected),1e-6)
                        self.assertAlmostEqual(math.dist(shoulder,elbow),length,places=5)
                        self.assertAlmostEqual(math.dist(hand,elbow),length,places=5)
                        self.assertLess(elbow[2],0)
                        if previous is not None:
                            self.assertLess(math.dist(previous,elbow),.02)
                        previous = elbow

    def test_relaxed_arms_and_boxing_guard(self):
        for style in ("plain","sport","boxer"):
            with self.subTest(style=style):
                script = """function scene({actor,params,t}) {
                    actor('a',[t,0,0],{style:params.style,lean:.1,twist:20,duck:.15})
                }"""
                _, doc = self.bake(source=script,frames=2,params=dict(style=style))
                tracks = self.translations(doc,2)
                for side in ("left","right"):
                    key = "a/"+side
                    if style == "plain":
                        elbow = tracks[key+"ArmJoint"][0]
                        shoulder = tuple(2*m-e for m,e in zip(tracks[key+"ArmA"][0],elbow))
                    else:
                        shoulder = tracks[key+"Shoulder"][0]
                        elbow = tuple(2*m-s for m,s in zip(tracks[key+"Arm"][0],shoulder))
                    self.assertGreater(shoulder[1]-elbow[1],.31)
                    self.assertLess(abs(elbow[2]-shoulder[2]),.09)

        _, doc = self.bake(params={"detailed":True})
        tracks = self.translations(doc,75)
        for actor in ("blue","red"):
            for side in ("left","right"):
                key = actor+"/"+side
                arm = [tuple(2*(m-s) for m,s in zip(mid,shoulder))
                       for mid,shoulder in zip(tracks[key+"Arm"], tracks[key+"Shoulder"])]
                self.assertLess(max(map(math.dist,arm,arm[1:])),.17)
                self.assertGreater(tracks[key+"Glove"][0][2],tracks[key+"Shoulder"][0][2])

    def test_bad_contacts_reject_the_edit(self):
        script = """function scene({actor,contact,camera,frame}) {
            const a=actor('a',[0,0,0],{targets:{rightHand:[-2,1.3,0]}})
            camera([0,1,4])
            if(frame===3) contact('handoff',a.rightHand,[-2,1.3,0])
        }"""
        with self.assertRaisesRegex(Exception, r"Frame 3 .*handoff.*cm gap"):
            self.bake(source=script)
        with self.assertRaisesRegex(Exception, "outside camera view"):
            self.bake(source=script.replace("a.rightHand,[-2,1.3,0]", "a.head,a.head").replace("[0,1,4]", "[10,1,4],[10,1,0]"))
        meta, _ = self.bake(source=script.replace("if(frame===3)", "if(false)"), frames=4)
        self.assertEqual(meta["reach_warnings"][0]["limb"], "a/rightHand")
        self.assertGreater(meta["reach_warnings"][0]["unreachable_cm"], 100)

    def test_portrait_and_optional_detailed_actors(self):
        meta, _ = self.bake(aspect=9/16, frames=90)
        self.assertEqual(meta["reach_warnings"], [])
        rich, glb = self.bake(params={"detailed": True})
        self.assertEqual(rich["reach_warnings"], [])
        self.assertGreater(len(rich["owners"]), len(meta["owners"]))
        self.assertIn("KHR_lights_punctual", glb["extensionsUsed"])
        self.assertTrue(set(meta["objects"]).issubset(rich["objects"]))

    def test_legacy_local_targets_and_invalid_geometry(self):
        script = """function scene({actor,box}) {
            actor('a',[0,0,0],{rightHand:[-.1,1.35,.3],stride:.5})
            box('ground',[0,-.5,0],[4,1,4],'#113355')
        }"""
        meta, _ = self.bake(source=script, frames=3)
        self.assertEqual(len(meta["objects"]), 2)
        with self.assertRaisesRegex(ValueError, "Triangle index"):
            self.bake(source="""function scene({mesh}) {
                mesh('m',[0,0,0],[[0,0,0],[1,0,0],[0,1,0]],[0,1,3],'#ffffff')
            }""")

    def test_names_may_repeat_and_change(self):
        shot = """function scene({box, camera}) {
            for (let i = 0; i < 2; ++i)
                box('box' + i, [i,0,0], [1,1,1], '#ff0000', {name:'Красный куб'});
            camera([0,1,5])
        }"""
        original, _ = self.bake(source=shot)
        edited, _ = self.bake(source=shot.replace("Красный куб", "Куб"))
        clone, _ = self.bake(source=shot, id=uuid.uuid4().hex)
        self.assertEqual(len(set(original["owners"])), 2)
        self.assertEqual(original["owners"], edited["owners"])
        self.assertTrue(set(original["owners"]).isdisjoint(clone["owners"]))

    def test_duplicate_key_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique key"):
            self.bake(source=self.spec["source"].replace("actor('blue'", "actor('red'"))


if __name__ == "__main__":
    unittest.main()
