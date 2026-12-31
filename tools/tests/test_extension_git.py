"""Exercise extension Git operations against disposable local repositories."""

import json
import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import git

import modules.shared  # noqa: F401 -- initialize Forge before UI imports
from modules import cache, extensions, launch_utils, ui_extensions
from modules.gitpython_hack import Repo
from tools.tests.test_runtime_efficiency import load_definitions


class ExtensionGitListTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(cache, "cache_dir", str(self.root / "cache")))
        self.enterContext(patch.object(cache, "caches", {}))
        self.items = self.enterContext(patch.object(extensions, "extensions", []))
        self.enterContext(patch.object(extensions, "list_extensions"))
        self.enterContext(patch.object(extensions.Extension, "do_read_info_from_repo", self.read_repo))

    @staticmethod
    def read_repo(ext):
        ext.remote = f"https://example.invalid/{ext.name}"

    def add(self, name, *, git_dir=True, **kwargs):
        path = self.root / name
        path.mkdir()
        if git_dir:
            (path / ".git").mkdir()
        ext = extensions.Extension(name, str(path), **kwargs)
        self.items.append(ext)
        return ext

    def api_list(self):
        api = load_definitions("modules/api/api.py", {"Api"}, {"Depends": Mock(), "HTTPBase": Mock()})["Api"]
        return api.get_extensions_list(None)

    def test_preload_and_api_each_open_one_connection_and_stop_probing_after_two_directories(self):
        store = cache.cache("extensions-git")
        for name in ("a", "b", "c"):
            self.add(name)
        with (
            patch.object(store, "_connect", wraps=store._connect) as connect,
            patch.object(extensions, "os", wraps=os) as fs,
        ):
            ui_extensions.preload_extensions_git_metadata()
            connect.assert_called_once()
            self.assertEqual(fs.path.isdir.call_count, 2)
            for ext in self.items:
                ext.have_info_from_repo = False
                ext.do_read_info_from_repo = Mock(side_effect=AssertionError("lost cache hit"))
            connect.reset_mock()
            self.assertEqual([row["name"] for row in self.api_list()], ["a", "b", "c"])
            connect.assert_called_once()

    def test_builtin_loaded_pointer_and_missing_do_not_create_a_cache(self):
        builtin = self.add("builtin", is_builtin=True)
        loaded = self.add("loaded")
        loaded.have_info_from_repo = True
        pointer = self.add("pointer", git_dir=False)
        (self.root / "pointer" / ".git").write_text("gitdir: elsewhere", encoding="utf-8")
        missing = self.add("missing", git_dir=False)
        with patch.object(sqlite3, "connect", wraps=sqlite3.connect) as connect:
            ui_extensions.preload_extensions_git_metadata()
            connect.assert_not_called()
        self.assertEqual((builtin.status, loaded.status, pointer.status, missing.status), ("", "", "unknown", "unknown"))
        self.assertTrue(pointer.have_info_from_repo)
        self.assertFalse(missing.have_info_from_repo)
        (self.root / "missing" / ".git").mkdir()
        store = cache.cache("extensions-git")
        with (
            patch.object(store, "connection_scope", wraps=store.connection_scope) as scope,
            patch.object(extensions, "os", wraps=os) as fs,
        ):
            ui_extensions.preload_extensions_git_metadata()
            scope.assert_not_called()
            fs.path.isdir.assert_not_called()
            fs.stat.assert_called_once_with(str(self.root / "missing" / ".git"))
        self.assertTrue(missing.have_info_from_repo)

    def test_api_keeps_order_and_reads_an_extension_reset_during_the_scan(self):
        first = self.add("first")
        disabled = self.add("disabled", enabled=False)
        disabled.have_info_from_repo = True
        disabled.status = "latest"
        self.add("missing", git_dir=False)
        self.add("last")

        def refresh():
            self.read_repo(first)
            disabled.have_info_from_repo = False
            self.items.clear()

        first.do_read_info_from_repo = refresh
        self.assertEqual(
            [(row["name"], row["enabled"]) for row in self.api_list()],
            [("first", True), ("disabled", False), ("last", True)],
        )
        self.assertEqual(disabled.status, "latest")

    def test_missing_cache_directory_does_not_hide_git_pointers(self):
        pointer = self.add("pointer", git_dir=False)
        (self.root / "pointer" / ".git").write_text("gitdir: elsewhere", encoding="utf-8")
        first, second = self.add("first"), self.add("second")
        with patch.object(cache, "MetadataCache", side_effect=FileNotFoundError):
            self.assertEqual([row["name"] for row in self.api_list()], ["pointer"])
            pointer.have_info_from_repo = False
            ui_extensions.preload_extensions_git_metadata()
        self.assertTrue(pointer.have_info_from_repo)
        self.assertFalse(first.have_info_from_repo or second.have_info_from_repo)

    def test_transient_cache_initialization_failure_only_skips_the_affected_extension(self):
        first = self.add("first")
        self.add("second")
        self.add("third")
        store = cache.MetadataCache(self.root / "store")
        with (
            patch.object(cache, "MetadataCache", side_effect=[FileNotFoundError, store]),
            patch.object(store, "_connect", wraps=store._connect) as connect,
        ):
            self.assertEqual([row["name"] for row in self.api_list()], ["second", "third"])
            connect.assert_called_once()
        self.assertFalse(first.have_info_from_repo)
        self.assertEqual([row["name"] for row in self.api_list()], ["first", "second", "third"])

    def test_api_captures_each_row_before_reading_the_next_repository(self):
        first, second = self.add("first"), self.add("second")
        first.commit_date, first.commit_hash = 100, "11111111"

        def read_second():
            # A concurrent refresh of the first repository is partway through its update.
            first.commit_date = 200
            self.read_repo(second)

        second.do_read_info_from_repo = read_second
        rows = self.api_list()
        self.assertEqual((rows[0]["commit_date"], rows[0]["commit_hash"]), (100, "11111111"))
        self.assertEqual(first.commit_date, 200)

    def test_other_thread_can_read_committed_entries_and_replace_the_next_one(self):
        store = cache.cache("extensions-git")
        first, second = self.add("first"), self.add("second")
        second.read_info_from_repo()
        second.have_info_from_repo = False

        def update():
            self.assertEqual(store[first.name]["value"]["remote"], first.remote)
            entry = store[second.name]
            entry["value"]["version"] = "updated"
            store[second.name] = entry

        read = second.read_info_from_repo

        def read_after_update(**kwargs):
            pool.submit(update).result(timeout=5)
            read(**kwargs)

        with ThreadPoolExecutor(max_workers=1) as pool:
            second.read_info_from_repo = read_after_update
            ui_extensions.preload_extensions_git_metadata()
        self.assertEqual(second.version, "updated")

    def test_corrupt_entry_propagates_in_order_and_allows_retry(self):
        store = cache.cache("extensions-git")
        first, broken, last = self.add("first"), self.add("broken"), self.add("last")
        with closing(store._connect()) as connection, connection:
            connection.execute("INSERT INTO metadata VALUES (?, ?)", (store._key(broken.name), "{"))
        with self.assertRaises(json.JSONDecodeError):
            ui_extensions.preload_extensions_git_metadata()
        self.assertIn(first.name, store)
        self.assertFalse(broken.have_info_from_repo)
        self.assertFalse(last.have_info_from_repo)
        del store[broken.name]
        ui_extensions.preload_extensions_git_metadata()
        self.assertTrue(all(ext.have_info_from_repo for ext in self.items))


class ExtensionGitTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="forge git ")))
        # File transport is allowed only for these disposable fixtures, including submodules.
        stack.enter_context(patch.dict(os.environ, {"GIT_ALLOW_PROTOCOL": "file"}))
        self.source_path = self.root / "source repo 日本語"
        self.source = stack.enter_context(git.Repo.init(self.source_path, initial_branch="main"))
        with self.source.config_writer() as config:
            config.set_value("user", "name", "Forge Git Test")
            config.set_value("user", "email", "forge-test@example.invalid")
        self.first = self.commit("initial")
        self.installed = self.root / "extensions 日本語"
        self.installed.mkdir()
        stack.enter_context(patch.object(extensions, "extensions_dir", str(self.installed)))
        stack.enter_context(patch.object(extensions, "extensions", []))
        stack.enter_context(patch.object(ui_extensions.paths, "data_path", str(self.root)))
        stack.enter_context(patch.object(ui_extensions, "check_access"))
        stack.enter_context(patch.object(extensions, "list_extensions"))
        stack.enter_context(patch.object(ui_extensions, "extension_table", return_value="table"))
        import launch

        self.installer = stack.enter_context(patch.object(launch, "run_extension_installer"))

    def commit(self, content):
        (self.source_path / "payload.txt").write_text(content, encoding="utf-8")
        self.source.index.add(["payload.txt"])
        return self.source.index.commit(content)

    def install(self, name="extension repo", branch=None):
        result = ui_extensions.install_extension_from_url(name, self.source_path.as_uri(), branch)
        target = self.installed / name
        self.assertEqual(result[0], "table")
        self.installer.assert_called_once_with(str(target))
        self.assertFalse((self.root / "tmp" / name).exists())
        return target

    def extension(self, target):
        metadata = extensions.ExtensionMetadata(target, target.name)
        extension = extensions.Extension(target.name, str(target), metadata=metadata)
        extension.do_read_info_from_repo()
        self.assertEqual(extension.branch, "main")
        self.assertEqual(extension.remote, self.source_path.as_uri())
        self.assertEqual(extension.commit_hash, self.first.hexsha)
        self.assertEqual(extension.version, self.first.hexsha[:8])
        return extension

    def test_default_branch_clone_reads_metadata_and_reports_latest(self):
        target = self.install()
        self.assertEqual((target / "payload.txt").read_text(encoding="utf-8"), "initial")
        extension = self.extension(target)
        extension.check_updates()
        self.assertFalse(extension.can_update)
        self.assertEqual(extension.status, "latest")

    def test_explicit_branch_clone_selects_requested_commit(self):
        self.source.git.checkout("-b", "feature")
        selected = self.commit("feature branch")
        self.source.git.checkout("main")
        target = self.install(branch="feature")
        with Repo(target) as repo:
            self.assertEqual(repo.active_branch.name, "feature")
            self.assertEqual(repo.head.commit.hexsha, selected.hexsha)

    def test_submodule_checkout_survives_move_to_extension_directory(self):
        sub_path = self.root / "submodule source"
        with git.Repo.init(sub_path, initial_branch="main") as sub:
            (sub_path / "module.txt").write_text("submodule payload", encoding="utf-8")
            sub.index.add(["module.txt"])
            sub.index.commit(
                "submodule",
                author=git.Actor("Test", "test@example.invalid"),
                committer=git.Actor("Test", "test@example.invalid"),
            )
        self.source.create_submodule("nested", "nested/module", url=sub_path.as_uri(), branch="main")
        self.source.index.commit("add submodule")
        target = self.install()
        self.assertEqual((target / "nested/module/module.txt").read_text(encoding="utf-8"), "submodule payload")
        with Repo(target) as repo, repo.submodules[0].module() as sub:
            self.assertEqual(sub.head.commit.message.strip(), "submodule")

    def test_check_updates_and_fetch_reset_advance_to_remote_commit(self):
        target = self.install()
        extension = self.extension(target)
        second = self.commit("updated")
        extension.check_updates()
        self.assertTrue(extension.can_update)
        self.assertEqual(extension.status, "new commits")
        with Repo(target) as repo:
            self.assertEqual(repo.head.commit.hexsha, self.first.hexsha)
        (target / "payload.txt").write_text("local edit", encoding="utf-8")
        extension.fetch_and_reset_hard()
        self.assertFalse(extension.have_info_from_repo)
        extension.do_read_info_from_repo()
        self.assertEqual(extension.commit_hash, second.hexsha)
        self.assertEqual((target / "payload.txt").read_text(encoding="utf-8"), "updated")
        extension.check_updates()
        self.assertEqual(extension.status, "latest")

    def test_recursive_pull_preserves_unrelated_local_edits(self):
        target = self.install()
        (self.source_path / "local.txt").write_text("original", encoding="utf-8")
        self.source.index.add(["local.txt"])
        self.source.index.commit("add independent file")
        with redirect_stdout(StringIO()):
            launch_utils.git_pull_recursive(str(self.installed))
        (target / "local.txt").write_text("local edit", encoding="utf-8")
        second = self.commit("pull update")
        with redirect_stdout(StringIO()):
            launch_utils.git_pull_recursive(str(self.installed))
        with Repo(target) as repo:
            self.assertEqual(repo.head.commit.hexsha, second.hexsha)
        self.assertEqual((target / "local.txt").read_text(encoding="utf-8"), "local edit")

    def test_forge_object_reader_works_without_persistent_git_processes(self):
        target = self.install()
        with (
            Repo(target) as repo,
            patch.object(repo.git, "_get_persistent_cmd", side_effect=AssertionError("persistent process")),
        ):
            commit = repo.head.commit
            self.assertEqual(commit.hexsha, self.first.hexsha)
            self.assertEqual(commit.message.strip(), "initial")
            sha, kind, size = repo.git.get_object_header(commit.hexsha)
            self.assertEqual((sha, kind), (self.first.hexsha.encode("ascii"), b"commit"))
            stream_sha, stream_kind, stream_size, stream = repo.git.stream_object_data(commit.hexsha)
            self.assertEqual((stream_sha, stream_kind, stream_size), (sha, kind, size))
            self.assertEqual(len(stream.read()), size)


if __name__ == "__main__":
    unittest.main()
