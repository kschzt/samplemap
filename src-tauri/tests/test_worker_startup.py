import contextlib
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


spec = importlib.util.spec_from_file_location(
    "worker", Path(__file__).parents[1] / "python" / "worker.py"
)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class WorkerStartupTests(unittest.TestCase):
    def test_existing_parser_broken_clap_is_replaced_before_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "laion_clap.py").write_text(
                "import argparse\nargparse.ArgumentParser().parse_args()\n"
            )
            dist = root / "laion_clap-1.1.5.dist-info"
            dist.mkdir()
            metadata = dist / "METADATA"
            with (
                mock.patch.dict(os.environ, {"PYTHONPATH": str(root)}),
                mock.patch.object(worker, "venv_python", return_value=Path(sys.executable)),
                mock.patch.object(subprocess, "check_call") as install,
            ):
                for version in ("1.1.5", "1.1.7"):
                    metadata.write_text(f"Name: laion-clap\nVersion: {version}\n")
                    worker.ensure_venv_and_deps()
                    if version == "1.1.5":
                        self.assertIn("laion-clap==1.1.7", install.call_args.args[0])
                    else:
                        install.assert_not_called()
                    install.reset_mock()

    def test_default_checkpoint_uses_matching_encoder(self):
        clap = mock.Mock()
        with mock.patch.dict(sys.modules, {"laion_clap": clap, "torch": mock.Mock()}):
            worker.load_model()
        clap.CLAP_Module.assert_called_once_with(enable_fusion=False, amodel="HTSAT-tiny")
        clap.CLAP_Module.return_value.load_ckpt.assert_called_once_with()

    def test_unknown_worker_flag_is_still_an_error(self):
        with (
            mock.patch.object(worker, "ensure_venv_and_deps"),
            mock.patch.object(worker, "reexec_in_venv"),
            mock.patch.object(sys, "argv", ["worker.py", "db", "all", "--typo"]),
            contextlib.redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as error,
        ):
            worker.main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("unrecognized arguments: --typo", stderr.getvalue())
