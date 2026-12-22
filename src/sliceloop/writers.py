"""Writers of the sliceloop problem-input format (problem.json + blocks/*.json).

Python mirror of wolfram/SliceWrite.wl, function for function, and with the
same output byte for byte (WL's Export[..., "JSON"] layout).

  nf                      NumberForm[SetPrecision[x,prec], prec, ExponentFunction->Null]
                          -> fixed-point decimal, exactly `prec` significant digits
  sanitiseLabelForFilename
  toJsonConstantBlock / toJsonSampledBlock
  WriteConstantBlockFile / WriteSampledBlockFile
  WriteSliceProblemFile
  exportJson              Export[...,"JSON"]: tab indent, no space after ':' or ','

Numbers in = flint arb (formatted here at `prec` digits) or pre-formatted strings
or ints (pass through, as in WL where nf[x_Integer] := x).  python-flint is not
imported here: an arb is used only through its .mid().str() methods.

The problem file lists its sampled blocks under "sampled_blocks".
"""
import json
import os
import re


# ---------- number formatting (nf mirror) ----------

def nf(x, prec):
    """Fixed-point decimal with exactly `prec` significant digits (no exponent),
    mirroring NumberForm[SetPrecision[x,prec], prec, ExponentFunction->(Null&)].
    ints pass through; strings are assumed pre-formatted."""
    if isinstance(x, (int, str)):
        return x
    s = x.mid().str(prec, radius=False)          # arb -> possibly scientific
    return _to_fixed_point(s, prec)


def _to_fixed_point(s, prec):
    neg = s.startswith("-")
    if neg:
        s = s[1:]
    if "e" in s or "E" in s:
        m, e = re.split("[eE]", s)
        exp = int(e)
    else:
        m, exp = s, 0
    if "." in m:
        ip, fp = m.split(".")
    else:
        ip, fp = m, ""
    digits = (ip + fp).lstrip("0")
    if digits == "":
        return "0"
    # position of the decimal point relative to the significant digits
    point = len(ip.lstrip("0")) if ip.lstrip("0") else -(len(fp) - len(fp.lstrip("0")))
    point += exp
    digits = (digits + "0" * prec)[:prec]        # exactly prec significant digits
    if point <= 0:
        out = "0." + "0" * (-point) + digits
    elif point >= len(digits):
        out = digits + "0" * (point - len(digits)) + "."
    else:
        out = digits[:point] + "." + digits[point:]
    return ("-" if neg else "") + out


def toJsonNumber(x, prec):
    """ToString@nf — ALWAYS a string (WL stores even integers as \"1\", \"0\")."""
    return str(nf(x, prec))


def toJsonNumberArray(xs, prec):
    return [toJsonNumber(x, prec) for x in xs]


# ---------- filenames / export ----------

def sanitiseLabelForFilename(s):
    s = re.sub(r"[^A-Za-z0-9_.+\-]", "_", s.strip("_"))
    return re.sub(r"_+", "_", s)


def exportJson(path, obj):
    if not path.endswith(".json"):
        raise ValueError(f"Expected .json extension: {path}")
    s = json.dumps(obj, indent="\t", separators=(",", ":"))
    s = s.replace("/", "\\/")            # WL Export escapes forward slashes
    tmp = path + ".tmp"                  # atomic: an interrupted write must never
    with open(tmp, "w") as f:            # leave a truncated .json behind
        f.write(s)
    os.replace(tmp, path)


# ---------- block converters ----------

def toJsonConstantBlock(dim, values, prec):
    return {"dim": dim,
            "values": [[[toJsonNumber(v, prec) for v in row] for row in mat]
                       for mat in values]}


def toJsonSampledBlock(dim, grid_x, samples, initial_active_0based, prec):
    n = len(grid_x)
    init = sorted(set(initial_active_0based))
    if init and not (0 <= init[0] and init[-1] < n):
        raise ValueError(f"initial_active out of range for grid length {n}: {init}")
    return {"dim": dim,
            "grid_x": toJsonNumberArray(grid_x, prec),
            "samples": [[[[toJsonNumber(v, prec) for v in ks] for ks in ns]
                         for ns in ss] for ss in samples],
            "initial_active": init}


# ---------- writers (return the manifest entry, like the WL versions) ----------

def WriteConstantBlockFile(dirpath, label, dim, values, prec):
    os.makedirs(os.path.join(dirpath, "blocks"), exist_ok=True)
    rel = "blocks/const_" + sanitiseLabelForFilename(label) + ".json"
    exportJson(os.path.join(dirpath, rel),
               toJsonConstantBlock(dim, values, prec))
    return {"label": label, "file": rel}


def WriteSampledBlockFile(dirpath, label, dim, grid_x, samples,
                          initial_active_0based, prec, filename=None):
    # filename: generic override for the on-disk name (default derives from the
    # label, whose sanitisation cannot produce every legal filename, e.g. '=')
    os.makedirs(os.path.join(dirpath, "blocks"), exist_ok=True)
    rel = "blocks/" + filename if filename else \
        "blocks/grid_" + sanitiseLabelForFilename(label) + ".json"
    exportJson(os.path.join(dirpath, rel),
               toJsonSampledBlock(dim, grid_x, samples,
                                  initial_active_0based, prec))
    return {"label": label, "file": rel}


def _normaliseEntry(entry):
    # mirror of SliceWrite.wl normaliseEntry: the documented manifest-entry key
    # "initial_active_override" is 1-based; convert to sorted deduped 0-based
    if "initial_active_override" in entry:
        entry = dict(entry)
        entry["initial_active_override"] = sorted(
            {i - 1 for i in entry["initial_active_override"]})
    return entry


def WriteSliceProblemFile(dirpath, name, objective, normalization,
                          constant_entries, sampled_entries, prec):
    os.makedirs(dirpath, exist_ok=True)
    path = os.path.join(dirpath, name)
    obj = {"objective": toJsonNumberArray(objective, prec),
           "normalization": toJsonNumberArray(normalization, prec),
           "constant_blocks": [_normaliseEntry(e) for e in constant_entries],
           "sampled_blocks": [_normaliseEntry(e) for e in sampled_entries]}
    exportJson(path, obj)
    return path
