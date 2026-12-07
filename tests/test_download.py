import importlib.util
import zipfile
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("download_mind", Path(__file__).parents[1] / "scripts" / "download_mind.py")
download_mind = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download_mind)

FILES = {"behaviors.tsv": "1\tU1\t11/15/2019 1:00:00 AM\t\tN1-1\n", "news.tsv": "N1\tnews\tx\tt\ta\tu\t[]\t[]\n",
         "entity_embedding.vec": "Q1\t0.1\n"}


def make_zip(path, prefix="", inner=None):
    with zipfile.ZipFile(path, "w") as z:
        if inner:
            z.write(inner, inner.name)
        else:
            for name, text in FILES.items():
                z.writestr(prefix + name, text)
    return path


@pytest.mark.parametrize("layout", ["flat", "folder", "nested_zip"])
def test_extract_finds_split_files(tmp_path, layout):
    if layout == "nested_zip":
        archive = make_zip(tmp_path / "outer.zip", inner=make_zip(tmp_path / "MINDlarge_train.zip", "MINDlarge_train/"))
    else:
        archive = make_zip(tmp_path / "a.zip", "" if layout == "flat" else "MINDlarge_train/")
    target = tmp_path / "raw" / "MINDlarge_train"
    download_mind.extract(archive, target)
    assert download_mind.flatten_split(target)
    for name, text in FILES.items():
        assert (target / name).read_text() == text


def test_extract_reports_missing_files(tmp_path):
    with zipfile.ZipFile(tmp_path / "bad.zip", "w") as z:
        z.writestr("readme.txt", "x")
    target = tmp_path / "raw" / "MINDlarge_train"
    download_mind.extract(tmp_path / "bad.zip", target)
    assert not download_mind.flatten_split(target)
    assert "readme.txt" in download_mind.show_tree(target)
