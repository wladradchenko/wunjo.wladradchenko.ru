# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the plugin and generator boundary without a live editor or paid jobs."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from control.tools import plugins
except ModuleNotFoundError as error:
    if error.name not in ("mcp", "mcp.server", "mcp.server.fastmcp"):
        raise
    raise unittest.SkipTest("Requires the Wunjo MCP environment") from error


class ChatMentionTest(unittest.TestCase):
    def setUp(self):
        self.app = Mock()
        self.tools = SimpleNamespace(tool=lambda: lambda fn: setattr(self.tools, fn.__name__, fn))
        plugins.register(self.tools, SimpleNamespace(get_resolve=lambda _: SimpleNamespace(_app=self.app)))
        self.ready = dict(state="done", path="/cache/short.mp4", frames=25, bin_id="15")

    def test_run_only_selected_frames(self):
        self.app._call.side_effect = [self.ready, "job", {"state": "done", "message": "OK"}]
        self.assertEqual(self.tools.run_plugin(None, "test", "ref:cut"), "OK")
        payload = json.loads(self.app._call.call_args_list[1].args[2])
        self.assertEqual(payload["clips"], [{"bin_id": "15", "path": "/cache/short.mp4", "in": 0, "out": 24}])
        self.app.get_clip_properties.assert_not_called()

    def test_multiple_inputs_and_repeated_mentions(self):
        self.app._call.side_effect = [self.ready, dict(self.ready, path="/photos/a.png"), True]
        fields = {"references": {"video1": {"mention": "ref:cut"}, "image1": {"mention": "ref:photo"}},
                  "other": {"mention": "ref:cut"}, "prompt": "See ref:cut"}
        self.assertEqual(self.tools.generator_card_set(None, "card", fields), "Updated.")
        self.assertEqual(json.loads(self.app._call.call_args.args[2]),
                         {"references": {"video1": "/cache/short.mp4", "image1": "/photos/a.png"},
                          "other": "/cache/short.mp4", "prompt": "See ref:cut"})

    def test_stale_cut_never_substitutes_the_original(self):
        self.app._call.return_value = {"error": "Stale cut"}
        self.assertIn("Stale cut", self.tools.run_plugin(None, "test", "ref:cut"))
        self.assertIn("Stale cut", self.tools.generator_card_create(None, "test", {"video": {"mention": "ref:cut"}}))
        self.assertEqual([call.args[0] for call in self.app._call.call_args_list], ["scriptMentionMedia"] * 2)

    @patch.object(plugins.time, "sleep")
    def test_zone_poll_keeps_job_and_reference(self, _sleep):
        self.app._call.side_effect = [json.dumps(dict(id="A", state="running")), json.dumps(self.ready)]
        self.assertEqual(self.tools.prepare_mentioned_media(None, "ref:zone"), self.ready)
        self.app._call.assert_called_with("scriptMentionMedia", "ref:zone", "A")

    def test_plain_bin_id_still_uses_full_source(self):
        self.app.get_clip_properties.return_value = dict(url="/original.mp4", duration=200)
        self.app._call.side_effect = ["job", {"state": "done", "message": "OK"}]
        self.assertEqual(self.tools.run_plugin(None, "test", "15"), "OK")
        payload = json.loads(self.app._call.call_args_list[0].args[2])
        self.assertEqual(payload["clips"], [{"bin_id": "15", "path": "/original.mp4", "in": 0, "out": 199}])
