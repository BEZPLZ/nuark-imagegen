"""praxicon v1 is retired (2026-12-22): no icon tool passes it and gen.py refuses it. No GPU, no ComfyUI.

    venv\\Scripts\\python.exe -m unittest discover -s tools -p "test_*.py"
"""

import contextlib
import io
import os
import subprocess
import sys
import types
import unittest
from unittest import mock

import gen
import gen_icon
import icon

HERE = os.path.dirname(os.path.abspath(__file__))
PRAX_TOOLS = "Q:/claude/nuark/docs/art-production/tools"


class RetiredLora(unittest.TestCase):
    def test_gen_refuses_praxicon_in_any_spelling(self):
        for name in ("praxicon-v1-000005.safetensors", "Praxicon-v1.safetensors", "old\\praxicon-v1.safetensors",
                     "old/praxicon-v2.safetensors"):
            with self.subTest(name), self.assertRaises(SystemExit) as e:
                gen.refuse_retired(name)
            self.assertIn("PLAN-lora-replacement.md", str(e.exception.code))

    def test_gen_command_line_refuses_before_it_calls_comfy(self):
        r = subprocess.run([sys.executable, f"{HERE}/gen.py", "--prompt", "x", "--lora", "praxicon-v1.safetensors"],
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("retired", r.stderr)

    def test_gen_still_takes_no_lora_or_another_one(self):
        gen.refuse_retired(None)
        gen.refuse_retired("some-other-style.safetensors")

    def test_icon_gen_passes_no_lora(self):
        ok = types.SimpleNamespace(returncode=0, stdout="", stderr="")
        with mock.patch.object(icon.subprocess, "run", return_value=ok) as run:
            icon.gen("a cap", "text", "out", "i1", 2, 1, init="a.png", denoise=0.4, steps=30)
        cmd = run.call_args[0][0]
        self.assertNotIn("--lora", cmd)
        self.assertEqual(cmd[cmd.index("--init") + 1], "a.png")
        self.assertEqual(cmd[cmd.index("--denoise") + 1], "0.4")

    def test_gen_icon_prompt_has_no_trigger_word(self):
        self.assertNotIn("praxicon", gen_icon.brief_to_prompt("A cap with a mineral plate."))

    def test_no_tool_names_the_lora_file(self):
        paths = [f"{HERE}/{n}" for n in ("icon.py", "gen_icon.py")] + [f"{PRAX_TOOLS}/accessory_grades.py"]
        for p in paths:
            with self.subTest(p), open(p, encoding="utf-8") as f:
                t = f.read()
                self.assertNotIn("praxicon", t)
                self.assertNotIn("--lora", t)

    def test_the_file_is_not_where_comfy_looks(self):
        loras = f"{HERE}/../ComfyUI_windows_portable/ComfyUI/models/loras"
        self.assertEqual([n for n in os.listdir(loras) if n.lower().startswith("praxicon")], [])

    def test_icon_tool_help_has_no_strength_flag(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            icon.main(["finish", "--help"])
        self.assertNotIn("--strength", out.getvalue())


if __name__ == "__main__":
    unittest.main()
