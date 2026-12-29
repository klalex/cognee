"""``guess_file_type`` must detect extensions case-insensitively.

Extensions are case-insensitive by convention, but the extension-based mapping
only matched lowercase. For types with no magic-number signature
(csv/md/json/xml/yaml), an uppercase extension fell through to
``filetype.guess``, returned ``None``, and was mislabeled ``text/plain`` — so a
``data.CSV`` was classified as a plain ``TextDocument`` instead of a
``CsvDocument`` (the crash for these was fixed in #3662, but the wrong type
survived). PDFs and other magic-number formats are unaffected either way.
"""

import io
from zipfile import ZipFile

import pytest

from cognee.infrastructure.files.utils.guess_file_type import guess_file_type

# Content with no magic number, so detection depends on the extension.
_CSV_BYTES = b"name,age\nJohn,30\nJane,25\n"


@pytest.mark.parametrize(
    "name, expected_mime, expected_ext",
    [
        ("data.csv", "text/csv", "csv"),
        ("data.CSV", "text/csv", "csv"),
        ("notes.md", "text/markdown", "md"),
        ("notes.MD", "text/markdown", "md"),
        ("page.mdx", "text/markdown", "md"),
        ("conf.json", "application/json", "json"),
        ("conf.JSON", "application/json", "json"),
        ("doc.XML", "application/xml", "xml"),
        ("conf.YAML", "application/yaml", "yaml"),
    ],
)
def test_extension_detection_is_case_insensitive(name, expected_mime, expected_ext):
    file_type = guess_file_type(io.BytesIO(_CSV_BYTES), name=name)
    assert file_type.mime == expected_mime
    assert file_type.extension == expected_ext


def test_uppercase_txt_is_still_plain_text():
    file_type = guess_file_type(io.BytesIO(b"just some text"), name="README.TXT")
    assert file_type.mime == "text/plain"


def test_docx_stream_with_late_word_part_preserves_position(tmp_path):
    path = tmp_path / "report.DOCX"
    with ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", " " * 9000)
        archive.writestr("_rels/.rels", "")
        archive.writestr("word/document.xml", "")

    with path.open("rb") as stream:
        stream.seek(3)
        assert guess_file_type(stream).extension == "docx"
        assert stream.tell() == 3

    stream = io.BytesIO(path.read_bytes())
    assert guess_file_type(stream, name=path.name).extension == "docx"


@pytest.mark.parametrize("truncate", [False, True])
def test_non_word_or_truncated_zip_is_not_docx(truncate):
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.writestr("[Content_Types].xml", "")
        archive.writestr("_rels/.rels", "")
        archive.writestr("other.xml", "")
    if truncate:
        stream.truncate(stream.tell() - 22)
    stream.seek(0)
    assert guess_file_type(stream, name="report.docx").mime == "application/zip"
    assert stream.tell() == 0
