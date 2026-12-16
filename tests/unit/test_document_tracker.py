"""tool_parse.py：文档解析与增量追踪。

DocumentTracker 是这个项目「不重复解析同一份 PDF」的关键，
它的三种状态（new / changed / unchanged）必须严格区分：
判错会导致要么重复烧算力，要么新内容被当成旧的跳过。
全部用例都在 tmp_path 下跑，不碰项目真实的 output_dir。
"""

from __future__ import annotations

import hashlib
import json

import pytest

from tool_parse import DocumentTracker, find_md_file


@pytest.fixture
def tracker(tmp_path):
    return DocumentTracker(tmp_path / "manifest.json")


@pytest.fixture
def sample_file(tmp_path):
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"%PDF-1.4 fake content")
    return path


def test_starts_empty_when_manifest_absent(tracker):
    assert tracker.manifest == {"files": []}


def test_reads_existing_manifest(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": [{"path": "a", "md5": "x"}]}), "utf-8")

    assert DocumentTracker(manifest).manifest["files"][0]["path"] == "a"


def test_get_file_md5_matches_hashlib(tracker, sample_file):
    expected = hashlib.md5(sample_file.read_bytes()).hexdigest()

    assert tracker.get_file_md5(sample_file) == expected


def test_get_processed_md5_returns_none_for_unknown(tracker, sample_file):
    assert tracker.get_processed_md5(str(sample_file)) is None


def test_is_new_or_changed_reports_new(tracker, sample_file):
    assert tracker.is_new_or_changed(str(sample_file)) == (True, "new")


def test_is_new_or_changed_reports_unchanged(tracker, sample_file):
    tracker.mark_processed(str(sample_file))

    assert tracker.is_new_or_changed(str(sample_file)) == (False, "unchanged")


def test_is_new_or_changed_reports_changed(tracker, sample_file):
    tracker.mark_processed(str(sample_file))
    sample_file.write_bytes(b"%PDF-1.4 different content")

    assert tracker.is_new_or_changed(str(sample_file)) == (True, "changed")


def test_mark_processed_writes_manifest_to_disk(tracker, sample_file):
    tracker.mark_processed(str(sample_file))

    on_disk = json.loads(tracker.manifest_path.read_text(encoding="utf-8"))
    assert on_disk["files"][0]["path"] == str(sample_file)


def test_mark_processed_records_md5_and_mtime(tracker, sample_file):
    tracker.mark_processed(str(sample_file))

    entry = tracker.manifest["files"][0]
    assert entry["md5"] == tracker.get_file_md5(sample_file)
    assert entry["processed_at"] == str(sample_file.stat().st_mtime)


def test_mark_processed_is_idempotent(tracker, sample_file):
    tracker.mark_processed(str(sample_file))
    tracker.mark_processed(str(sample_file))

    # 去重逻辑在 mark_processed 里：先删旧记录再追加，重复调用不应堆积
    assert len(tracker.manifest["files"]) == 1


def test_manifest_survives_new_tracker_instance(tracker, sample_file):
    tracker.mark_processed(str(sample_file))

    reloaded = DocumentTracker(tracker.manifest_path)

    assert reloaded.get_processed_md5(str(sample_file)) is not None


def test_save_creates_parent_directory(tmp_path, sample_file):
    nested = tmp_path / "deep" / "nested" / "manifest.json"
    tracker = DocumentTracker(nested)

    tracker.mark_processed(str(sample_file))

    assert nested.exists()


def test_find_md_file_returns_path(tmp_path):
    doc_dir = tmp_path / "report"
    doc_dir.mkdir()
    md = doc_dir / "report.md"
    md.write_text("# 标题", encoding="utf-8")

    # output_dir 必须是 Path：函数内部用了 Path / 运算符
    assert find_md_file(tmp_path, "report.pdf") == str(md)


def test_find_md_file_returns_none_when_absent(tmp_path):
    assert find_md_file(tmp_path, "nothing.pdf") is None


def test_find_md_file_searches_recursively(tmp_path):
    doc_dir = tmp_path / "report" / "nested"
    doc_dir.mkdir(parents=True)
    md = doc_dir / "report.md"
    md.write_text("# 深层", encoding="utf-8")

    assert find_md_file(tmp_path, "report.pdf") == str(md)
