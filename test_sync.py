import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import main


class MirrorSyncTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dt = Mock()
        self.contents = {"a": b"one", "b": b"two"}
        self.dt.download.side_effect = self.contents.__getitem__
        self.dt.storage_versions.side_effect = lambda rows: {
            r["id"]: "md5:" + hashlib.md5(self.contents[r["id"]]).hexdigest()
            for r in rows
        }

    def sync(self, *ids):
        rows = [{"rel": k + ".md", "id": k, "linkId": "link"} for k in ids]
        return main.sync_folder(self.dt, rows, str(self.root / "context"))

    def test_consecutive_turns(self):
        cold = self.sync("a", "b")
        self.assertEqual(self.dt.download.call_count, 2)
        self.dt.download.reset_mock()
        self.assertEqual(cold, self.sync("a", "b"))
        self.dt.download.assert_not_called()
        self.contents["a"] = b"new"
        self.sync("a")
        self.dt.download.assert_called_once_with("a")
        self.assertEqual((self.root / "context/a.md").read_bytes(), b"new")
        self.assertFalse((self.root / "context/b.md").exists())

    def test_local_edits_and_missing_revision_force_refresh(self):
        self.sync("a")
        (self.root / "context/a.md").write_bytes(b"bad")
        self.sync("a")
        self.assertEqual((self.root / "context/a.md").read_bytes(), b"one")
        self.dt.storage_versions.side_effect = lambda rows: {}
        self.sync("a")
        self.assertEqual(self.dt.download.call_count, 3)

    def test_s3_version_must_match_downloaded_bytes(self):
        self.dt.storage_versions.side_effect = lambda rows: {"a": "md5:" + "0" * 32}
        self.sync("a")
        self.sync("a")
        self.assertEqual(self.dt.download.call_count, 2)

    def test_memory_uses_current_remote_baseline_after_local_edit(self):
        self.dt.gql.return_value = {"project": {"files": {"nodes": [
            {"path": "memory/bot/MEMORY.md", "id": "a", "linkId": "link"}
        ]}}}
        def mirror():
            return main.sync_memory(self.dt, "owner", "slug", "link", "memory/bot/", str(self.root))
        baseline = mirror()
        self.assertEqual(mirror(), baseline)
        self.assertEqual(self.dt.download.call_count, 1)
        (self.root / "memory/MEMORY.md").write_bytes(b"unpublished")
        self.assertEqual(mirror(), baseline)
        self.assertEqual(self.dt.download.call_count, 2)

    def test_opaque_revision_changes_and_broken_index_are_cache_misses(self):
        self.dt.storage_versions.side_effect = lambda rows: {"a": "azure:v1"}
        self.sync("a")
        self.sync("a")
        self.dt.download.assert_called_once_with("a")
        self.dt.storage_versions.side_effect = lambda rows: {"a": "azure:v2"}
        self.contents["a"] = b"new"
        self.sync("a")
        (self.root / ".context-versions.json").write_text("{")
        self.sync("a")
        self.assertEqual(self.dt.download.call_count, 3)

    def test_interrupted_download_keeps_previous_mirror_and_retries(self):
        self.sync("a", "b")
        self.contents.update(a=b"new a", b=b"new b")
        self.dt.download.side_effect = [b"new a", OSError("interrupted")]
        with self.assertRaises(OSError):
            self.sync("a", "b")
        self.assertEqual((self.root / "context/a.md").read_bytes(), b"one")
        self.dt.download.side_effect = self.contents.__getitem__
        self.sync("a", "b")
        self.assertEqual((self.root / "context/b.md").read_bytes(), b"new b")

    def test_notebook_deletes_only_visible_notes_removed_during_turn(self):
        names = [".notes.md", ".archive/note.md", "visible.md"]
        rows = [{"rel": name, "id": name, "linkId": "link"} for name in names]
        self.contents.update({name: b"note" for name in names})
        before = main.sync_folder(self.dt, rows, str(self.root / "memory"))
        # push_memory reads the project again before it writes or deletes.
        nodes = [{"path": "memory/bot/" + name, "id": name, "linkId": "link"} for name in names]

        def push():
            with patch.object(main, "list_files", return_value=nodes):
                return main.push_memory(self.dt, "owner", "project", "link", "key", "memory/bot/", before, str(self.root))

        self.assertEqual(push(), {"written": [], "deleted": [], "refused": []})
        self.dt.gql.assert_not_called()
        (self.root / "memory/visible.md").unlink()
        self.assertEqual(push()["deleted"], ["memory/bot/visible.md"])
        self.assertEqual(self.dt.gql.call_args.args[1], {"ids": ["visible.md"]})

    def test_old_server_falls_back_once_per_turn(self):
        dt = object.__new__(main.DataTorch)
        dt.gql = Mock(side_effect=RuntimeError('Cannot query field "storageFileVersions" on type "Query".'))
        rows = [{"id": "a", "linkId": "link"}]
        self.assertEqual(dt.storage_versions(rows), {})
        self.assertEqual(dt.storage_versions(rows), {})
        self.assertEqual(dt.gql.call_count, 1)
