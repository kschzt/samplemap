import importlib.util
import os
from pathlib import Path
import sqlite3
import tempfile
import types
import unittest
from unittest import mock
import wave


spec = importlib.util.spec_from_file_location(
    "worker", Path(__file__).parents[1] / "python" / "worker.py"
)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class WorkerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.db = self.root / "library.sqlite"
        self.samples = [self.root / "kick.wav", self.root / "snare.wav"]
        self.mtime = 1_700_000_000_000_000_000
        for path in self.samples:
            with wave.open(str(path), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(48000)
                audio.writeframes(b"\0\0" * 16)
            os.utime(path, ns=(self.mtime, self.mtime))
        soundfile = types.SimpleNamespace(
            info=lambda path: types.SimpleNamespace(frames=16, samplerate=48000)
        )
        patch = mock.patch.dict("sys.modules", {"soundfile": soundfile})
        patch.start()
        self.addCleanup(patch.stop)
        worker.ingest(self.db, self.root)
        with sqlite3.connect(self.db) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    file_id INTEGER PRIMARY KEY, dim INTEGER, vec BLOB
                );
                CREATE TABLE IF NOT EXISTS coords (
                    file_id INTEGER PRIMARY KEY, x REAL, y REAL
                );
                INSERT INTO embeddings SELECT id, 1, x'00000000' FROM files;
                INSERT INTO coords SELECT id, 0.25, 0.5 FROM files;
                """
            )

    def assert_only_changed_file_is_pending(self):
        with sqlite3.connect(self.db) as conn:
            pending = conn.execute(
                "SELECT path FROM files WHERE id NOT IN "
                "(SELECT file_id FROM embeddings)"
            ).fetchall()
            mapped = conn.execute(
                "SELECT path FROM files JOIN coords ON files.id = coords.file_id"
            ).fetchall()
        self.assertEqual(pending, [(str(self.samples[0]),)])
        self.assertEqual(mapped, [(str(self.samples[1]),)])

    def test_subsecond_mtime_change_invalidates_only_changed_file(self):
        os.utime(self.samples[0], ns=(self.mtime, self.mtime + 100))
        worker.ingest(self.db, self.root)
        self.assert_only_changed_file_is_pending()
        with sqlite3.connect(self.db) as conn:
            mtime = conn.execute(
                "SELECT mtime FROM files WHERE path = ?", (str(self.samples[0]),)
            ).fetchone()[0]
        self.assertEqual(mtime, self.samples[0].stat().st_mtime_ns)

    def test_size_change_invalidates_cache_with_unchanged_mtime(self):
        path = self.samples[0]
        path.write_bytes(path.read_bytes() + b"\0\0")
        os.utime(path, ns=(self.mtime, self.mtime))
        worker.ingest(self.db, self.root)
        self.assert_only_changed_file_is_pending()

    def test_failed_checkpoint_does_not_write_embeddings(self):
        with sqlite3.connect(self.db) as conn:
            for table in ("embeddings", "coords"):
                conn.execute(
                    f"DELETE FROM {table} WHERE file_id = "
                    "(SELECT id FROM files WHERE path = ?)",
                    (str(self.samples[0]),),
                )
        model = mock.Mock()
        model.load_ckpt.side_effect = RuntimeError("checkpoint download unavailable")
        model.to.return_value = model
        clap = types.SimpleNamespace(CLAP_Module=mock.Mock(return_value=model))
        torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False)
        )
        with (
            mock.patch.dict("sys.modules", {"laion_clap": clap, "torch": torch}),
            mock.patch.object(worker, "embed_files") as embed,
        ):
            embed.side_effect = AssertionError(
                "embedding attempted after checkpoint failure"
            )
            with self.assertRaisesRegex(
                RuntimeError, "pretrained CLAP checkpoint.*checkpoint download unavailable"
            ):
                worker.run_pipeline(self.db, dur=10, neighbors=50, min_dist=0.05)
            embed.assert_not_called()
        self.assert_only_changed_file_is_pending()

    def test_successful_checkpoint_returns_model_for_inference(self):
        model = mock.Mock()
        model.to.return_value = model
        clap = types.SimpleNamespace(CLAP_Module=mock.Mock(return_value=model))
        with mock.patch.dict("sys.modules", {"laion_clap": clap}):
            self.assertIs(worker.load_model(), model)
        model.load_ckpt.assert_called_once_with()
        model.eval.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
