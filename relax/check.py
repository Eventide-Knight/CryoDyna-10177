"""Offline, read-only checks of the historical structures. Does not run MD."""
import csv
import tempfile
from pathlib import Path

from run import ROOT, MANIFEST, prepare, verify
from structure import stereochemistry


def main():
    verify(ROOT / "measurements.csv", MANIFEST["measurements_sha256"])
    with (ROOT / "measurements.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    targets = [f"frame_{i:02d}" for i in range(1, 11)] + ["frame_09_preNVT"]
    if [r["frame"] for r in rows] != ["6CM9_ref"] + targets:
        raise ValueError("Wrong target set or order")
    with tempfile.TemporaryDirectory() as tmp:
        for row in rows[1:]:
            label = row["frame"]
            meta = MANIFEST["targets"][label]
            if row["stage"] != meta["stage"]:
                raise ValueError(f"{label}: starting stage mismatch")
            prepare(label, Path(tmp) / label)
            pdb = ROOT / "endpoints" / (label + ".pdb")
            verify(pdb, meta["endpoint_sha256"])
            actual = stereochemistry(pdb)
            for key, column in (("inverted", "inverted_after"), ("nonpro_cis", "cis_nonpro_after_n"),
                                ("twisted", "twisted_pep_after_n")):
                if len(actual[key]) != int(row[column]):
                    raise ValueError(f"{label}: wrong {key} count")
            print(label, {k: len(v) for k, v in actual.items()})
    print("PASS | 11 prepared structures | 33 endpoint counts | no MD run")


if __name__ == "__main__":
    main()
