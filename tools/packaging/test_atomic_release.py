"""Contract checks without a toolkit, GPU, release credentials or model."""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import atomic_release as release


class AtomicReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "dist"
        self.src = self.root / "component"
        self.src.mkdir()
        self.revision = "a" * 40
        self.version = release.project_version(release.engine.REPO / "engine")

    def component(self, target):
        platform, variant = target.rsplit("-", 1)
        files = []
        for name in release.programs(target):
            path = self.src / name
            if platform.startswith("windows"):
                header = bytearray(80)
                header[:2] = b"MZ"
                header[60] = 64
                header[64:70] = bytes.fromhex("504500006486")
            else:
                header = bytearray(64)
                header[:6] = b"\x7fELF\x02\x01"
                header[18] = 62
            path.write_bytes(header)
            path.chmod(0o755)
            files.append(
                {
                    "path": name,
                    "bytes": len(header),
                    "sha256": release.engine.sha256(path),
                }
            )
        release.write_json(
            self.src / "engine-component.json",
            {
                "schema_version": 2,
                "id": "strata-engine",
                "name": "strata-engine",
                "version": self.version,
                "platform": platform,
                "backend": "cuda",
                "variant": variant,
                "archs": ["sm_86"],
                "min_driver": {},
                "build_id": self.revision,
                "entrypoint": files[0]["path"],
                "files": files,
                "signature": None,
            },
        )

    def test_roundtrip_rehash_and_detect_tampering(self):
        target = ("windows" if os.name == "nt" else "linux") + "-x86_64-cuda13"
        self.component(target)
        path = self.src / release.programs(target)[-1]
        with path.open("ab") as stream:
            stream.write(b"fixture signature")
        with self.assertRaises(release.engine.ec.IntegrityProblem):
            release.verify(self.src, target)
        release.refresh(self.src)
        release.pack(self.src, target, self.out, self.revision)
        row = json.loads(next(self.out.glob("*.json")).read_text())
        archive = self.out / row["filename"]
        suffix = ".zip" if target.startswith("windows") else ".tar.gz"
        self.assertEqual(archive.name, f"atomic-engine-{self.version}-{target}{suffix}")
        self.assertEqual(row["sha256"], release.engine.sha256(archive))
        self.assertEqual(row["executable_paths"], release.programs(target))
        shutil.unpack_archive(archive, self.root / "moved")
        self.assertEqual(
            (self.root / "moved" / path.name).read_bytes(), path.read_bytes()
        )

    def test_refuse_wrong_matrix_and_extra_files(self):
        self.component("linux-x86_64-cuda12")
        with self.assertRaises(ValueError):
            release.verify(self.src, "linux-x86_64-cuda13")
        (self.src / "extra").touch()
        with self.assertRaisesRegex(ValueError, "component files"):
            release.verify(self.src, "linux-x86_64-cuda12")

    def test_release_channel_matches_engine_version(self):
        prefix = f"atomic-v{self.version}-"
        self.assertEqual(release.release_channel(prefix + "r1", self.version), "stable")
        self.assertEqual(release.release_channel(prefix + "pre.23", self.version), "prerelease")
        for tag in (prefix + "pre.0", prefix + "pre.", prefix + "r1-pre.1", "atomic-v0.0.0-pre.1"):
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                release.release_channel(tag, self.version)

    def test_refuse_incomplete_matrix(self):
        with self.assertRaises(FileNotFoundError):
            release.index(self.root, f"atomic-v{self.version}-r1", self.revision)


if __name__ == "__main__":
    unittest.main()
