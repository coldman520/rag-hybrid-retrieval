"""tool_file_utils.py：路径解析。

这是全项目最底层的工具，几乎所有「读文档」的入口都经过它，
所以异常契约要钉死：路径不存在时抛 ValueError，而不是返回 None。
返回 None 会让下游拿到 None 继续跑，故障点漂移到很远的地方。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tool_file_utils import PathHelper, get_doc_path, load


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("a/b/c.txt", "c"),
        ("C:/data/report.pdf", "report"),
        ("noext", "noext"),
        ("archive.tar.gz", "archive.tar"),
        (".env", ".env"),
    ],
    ids=["nested", "absolute", "no_extension", "double_extension", "dotfile"],
)
def test_get_file_name(raw, expected):
    assert PathHelper(raw).get_file_name() == expected


def test_get_doc_path_accepts_existing_absolute(tmp_path):
    target = tmp_path / "a.md"
    target.write_text("x", encoding="utf-8")

    assert PathHelper(str(target)).get_doc_path() == target


def test_get_doc_path_rejects_missing_absolute(tmp_path):
    missing = tmp_path / "nope.md"

    with pytest.raises(ValueError, match="没有找到需要解析的文件"):
        PathHelper(str(missing)).get_doc_path()


def test_get_doc_path_resolves_relative_against_project_root():
    # logger.py 一定存在于项目根，用它验证相对路径的自动拼接
    resolved = PathHelper("logger.py").get_doc_path()

    assert resolved.is_absolute()
    assert resolved.name == "logger.py"
    assert resolved.exists()


def test_get_doc_path_rejects_missing_relative():
    with pytest.raises(ValueError, match="没有找到需要解析的文件"):
        PathHelper("definitely_missing_file.md").get_doc_path()


def test_module_get_doc_path_accepts_existing_absolute(tmp_path):
    target = tmp_path / "b.md"
    target.write_text("x", encoding="utf-8")

    assert get_doc_path(str(target)) == target


def test_module_get_doc_path_rejects_missing(tmp_path):
    with pytest.raises(ValueError, match="没有找到需要解析的文件"):
        get_doc_path(str(tmp_path / "ghost.md"))


def test_module_get_doc_path_resolves_relative():
    assert get_doc_path("logger.py").exists()


def test_load_reads_manifest(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": [{"path": "a"}]}), encoding="utf-8")

    class Holder:
        manifest_path = manifest

    assert load(Holder()) == {"files": [{"path": "a"}]}


def test_load_returns_empty_skeleton_when_missing(tmp_path):
    class Holder:
        manifest_path = tmp_path / "absent.json"

    assert load(Holder()) == {"files": []}


def test_load_returns_empty_skeleton_when_corrupted(tmp_path):
    manifest = tmp_path / "broken.json"
    manifest.write_text("{not json", encoding="utf-8")

    class Holder:
        manifest_path = manifest

    assert load(Holder()) == {"files": []}


def test_load_swallows_bad_object_into_empty_skeleton():
    # 现状记录：load 是从 DocumentTracker 里搬过来的函数，依赖 self.manifest_path。
    # 传错对象时不会抛 AttributeError，而是被末尾的 `except Exception` 吞掉，
    # 只打印一行错误就返回空骨架。优点是上层永不崩，缺点是编程错误会被掩盖。
    # 这里固定当前行为；若将来把 except 收窄，这条用例应当同步改为 raises(AttributeError)。
    assert load(object()) == {"files": []}
