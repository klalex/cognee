from pathlib import Path
from typing import BinaryIO
from zipfile import BadZipFile, ZipFile

import filetype
from filetype.types.base import Type


class FileTypeException(Exception):
    """
    Represents an exception for file type errors.

    This exception is raised when an invalid file type is encountered. It includes a custom
    message to describe the error.

    Parameters:
    -----------

        - message (str): The message describing the exception error.
    """

    message: str

    def __init__(self, message: str):
        self.message = message


def _is_docx_package(file: str | Path | BinaryIO) -> bool:
    """Check the ZIP directory without extracting any document content."""
    position = None
    if not isinstance(file, (str, Path)):
        if not file.seekable():
            return False
        position = file.tell()

    try:
        with ZipFile(file) as archive:
            return {"[Content_Types].xml", "_rels/.rels", "word/document.xml"}.issubset(
                archive.namelist()
            )
    except BadZipFile:
        return False
    finally:
        if position is not None:
            file.seek(position)


def guess_file_type(file: str | Path | BinaryIO, name: str | None = None) -> filetype.Type:
    """
    Guess the file type from the given binary file stream.

    If the file type cannot be determined from content, attempts to infer from extension.
    If still unable to determine, raise a FileTypeException with an appropriate message.

    Parameters:
    -----------

        - file (str | Path | BinaryIO): A file path or binary stream to analyze.

    Returns:
    --------

        - filetype.Type: The guessed file type, represented as filetype.Type.
    """

    # Note: If file has .txt or .text extension, consider it a plain text file as filetype.guess may not detect it properly
    # as it contains no magic number encoding
    ext = None
    if isinstance(file, (str, Path)):
        ext = Path(file).suffix
    elif name is not None:
        ext = Path(name).suffix

    # File extensions are case-insensitive: a file named "data.CSV" must be
    # detected the same as "data.csv". Without this, uppercase extensions for
    # types that have no magic number (csv/md/json/xml/yaml) fall through to
    # filetype.guess, return None, and get mislabeled as text/plain — so e.g. a
    # ".CSV" is classified as a plain TextDocument instead of a CsvDocument.
    if ext is not None:
        ext = ext.lower()

    if ext in [".txt", ".text"]:
        file_type = Type("text/plain", "txt")
        return file_type

    if ext in [".csv"]:
        return Type("text/csv", "csv")

    # MDX is markdown with JSX components; it is read and cut as markdown.
    if ext in [".md", ".markdown", ".mdx"]:
        return Type("text/markdown", "md")

    if ext in [".json"]:
        return Type("application/json", "json")

    if ext in [".xml"]:
        return Type("application/xml", "xml")

    if ext in [".yaml", ".yml"]:
        return Type("application/yaml", "yaml")

    file_type = filetype.guess(file)

    # filetype only inspects the first few ZIP entries. Some DOCX producers
    # place the Word parts later in the archive, beyond its signature window.
    if file_type is not None and file_type.mime == "application/zip":
        stream_name = getattr(file, "name", None)
        if ext is None and isinstance(stream_name, str):
            ext = Path(stream_name).suffix.lower()
        if ext == ".docx" and _is_docx_package(file):
            return filetype.get_type(ext="docx")

    # If file type could not be determined consider it a plain text file as they don't have magic number encoding
    if file_type is None:
        file_type = Type("text/plain", "txt")

    return file_type
