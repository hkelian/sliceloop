"""The code stamp in solution.json (sliceloop.stamp)."""


def test_stamp_is_taken_once(monkeypatch):
    """A run keeps the stamp of the code it started on, even if the installed
    version changes before solution.json is written."""
    from sliceloop import stamp
    monkeypatch.setattr(stamp, "_STAMP", None)
    monkeypatch.setattr(stamp, "package_version", lambda: "1.0")
    first = stamp.run_stamp()
    monkeypatch.setattr(stamp, "package_version", lambda: "2.0")
    assert stamp.run_stamp() == first and first["version"] == "1.0"
