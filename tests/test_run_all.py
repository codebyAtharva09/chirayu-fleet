"""run_all accepts NASA's zip however it is packed, and writes only the files it needs."""
import io
import zipfile

import pytest

import run_all


def make_zip(path, layout):
    files = {name: f"content of {name}".encode() for name in run_all.NEEDED}
    with zipfile.ZipFile(path, "w") as zf:
        if layout == "flat":
            for name, data in files.items():
                zf.writestr(name, data)
        elif layout == "folder":
            for name, data in files.items():
                zf.writestr(f"6. Turbofan Engine Degradation/CMAPSSData/{name}", data)
        else:  # a zip inside the zip, as some NASA mirrors ship it
            inner = io.BytesIO()
            with zipfile.ZipFile(inner, "w") as iz:
                for name, data in files.items():
                    iz.writestr(name, data)
            zf.writestr("data/CMAPSSData.zip", inner.getvalue())
        zf.writestr("../evil.txt", b"never written")
    return files


@pytest.mark.parametrize("layout", ["flat", "folder", "nested"])
def test_unpack(tmp_path, layout):
    files = make_zip(tmp_path / "CMAPSSData.zip", layout)
    out = run_all.unpack(tmp_path / "CMAPSSData.zip")
    assert sorted(p.name for p in out.iterdir()) == sorted(files)
    assert all((out / name).read_bytes() == data for name, data in files.items())
    assert not (tmp_path / "evil.txt").exists()
