"""tool_parse.tool_file_parse：增量解析的分支控制。

这是整个解析链路上唯一需要「做决策」的地方：
已处理过就直接复用旧的 md，没处理过才真的去调 mineru。
三条分支各一个用例，任何一个判错都会造成重复烧算力或漏解析。
"""

from __future__ import annotations

import pytest

import tool_parse


@pytest.fixture
def patched(monkeypatch, tmp_path):
    """把模块级路径与解析入口全部指向 tmp_path，避免污染真实 output_dir。"""
    doc = tmp_path / "doc.pdf"
    doc.write_bytes(b"%PDF-1.4 fake")
    manifest = tmp_path / "manifest.json"

    monkeypatch.setattr(tool_parse, "manifest_dir", manifest)
    monkeypatch.setattr(tool_parse, "output_dir", tmp_path)
    monkeypatch.setattr(tool_parse, "get_doc_path", lambda _p: doc)

    return doc, manifest


def test_returns_cached_md_when_file_unchanged(patched, monkeypatch):
    doc, manifest = patched
    tool_parse.DocumentTracker(manifest).mark_processed(str(doc))
    monkeypatch.setattr(tool_parse, "find_md_file", lambda _o, _p: "/cache/doc.md")
    monkeypatch.setattr(
        tool_parse, "file_parse", lambda _p: pytest.fail("已处理过的文件不应重新解析")
    )

    assert tool_parse.tool_file_parse("doc.pdf") == "/cache/doc.md"


def test_parses_new_file_and_marks_it(patched, monkeypatch):
    doc, manifest = patched
    monkeypatch.setattr(tool_parse, "file_parse", lambda _p: "/fresh/doc.md")

    result = tool_parse.tool_file_parse("doc.pdf")

    assert result == "/fresh/doc.md"
    assert tool_parse.DocumentTracker(manifest).get_processed_md5(str(doc)) is not None


def test_reparses_when_content_changed(patched, monkeypatch):
    doc, manifest = patched
    tool_parse.DocumentTracker(manifest).mark_processed(str(doc))
    doc.write_bytes(b"%PDF-1.4 changed content")
    monkeypatch.setattr(tool_parse, "file_parse", lambda _p: "/fresh/doc.md")

    assert tool_parse.tool_file_parse("doc.pdf") == "/fresh/doc.md"


def test_file_parse_forwards_bytes_to_do_parse(patched, monkeypatch):
    doc, _manifest = patched
    captured = {}
    monkeypatch.setattr(tool_parse, "do_parse", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(tool_parse, "find_md_file", lambda _o, _p: "/parsed/doc.md")

    result = tool_parse.file_parse("doc.pdf")

    assert result == "/parsed/doc.md"
    assert captured["pdf_file_names"] == ["doc"]
    assert captured["pdf_bytes_list"] == [doc.read_bytes()]
    assert captured["p_lang_list"] == ["ch"]


def test_file_parse_reads_chinese_language_by_default(patched, monkeypatch):
    _doc, _manifest = patched
    captured = {}
    monkeypatch.setattr(tool_parse, "do_parse", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(tool_parse, "find_md_file", lambda _o, _p: None)

    tool_parse.file_parse("doc.pdf")

    # 中文 PDF 解析必须带 ch，否则结果会是中英混杂的乱码
    assert captured["p_lang_list"] == ["ch"]
