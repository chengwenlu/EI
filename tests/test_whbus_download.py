"""Download-boundary checks using small files; no public network or training."""

import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import zipfile

import download_whbus as download


class Response(io.BytesIO):
    def __init__(self, data, start, total, content_type="application/octet-stream"):
        super().__init__(data)
        self.status = 206
        self.headers = {"Content-Range": "bytes {}-{}/{}".format(start, start + len(data) - 1, total),
                        "Content-Type": content_type}


class DownloadTests(unittest.TestCase):
    def test_ssh_progress_uses_a_separate_channel_from_pipelined_data(self):
        data = MagicMock()
        progress = MagicMock()
        client = MagicMock()
        client.open_sftp.side_effect = [data, progress]
        with patch.object(download.Destination, "remote"):
            destination = download.Destination("/server/dataset/WHBUS", client)
        with patch("builtins.print"):
            destination.report({"status": "downloading"})
        data.open.assert_not_called()
        data.posix_rename.assert_not_called()
        progress.open.assert_called_once()
        progress.posix_rename.assert_called_once()
        destination.close()

    def test_mismatched_range_or_html_cannot_be_appended(self):
        spec = {"name": "buvimgs.zip", "size": 100, "id": "example"}
        responses = [Response(b"x" * 50, 0, 100), Response(b"x" * 50, 50, 100, "text/html")]
        for response in responses:
            with patch.object(download, "urlopen", return_value=response):
                with self.assertRaises(ValueError):
                    download.open_range(spec, 50)
            self.assertTrue(response.closed)

    def test_resume_appends_only_the_missing_bytes(self):
        content = download.ZIP_MAGIC + bytes(range(80))
        spec = {"name": "buvimgs.zip", "size": len(content), "id": "example"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "buvimgs.zip.part").write_bytes(content[:32])
            destination = download.Destination(tmp)
            with patch.object(download, "urlopen", return_value=Response(content[32:], 32, len(content))):
                with patch.object(destination, "report"):
                    download.transfer_file(destination, spec, {})
            self.assertEqual((root / "buvimgs.zip").read_bytes(), content)
            self.assertFalse((root / "buvimgs.zip.part").exists())

    def test_existing_wrong_size_is_preserved_and_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "buvimgs.zip"
            p.write_bytes(b"existing")
            with patch.object(download, "urlopen") as network:
                with self.assertRaises(ValueError):
                    download.transfer_file(download.Destination(tmp), download.FILES[-1], {})
            network.assert_not_called()
            self.assertEqual(p.read_bytes(), b"existing")

    def test_truncated_connection_resumes_at_the_saved_offset(self):
        content = download.ZIP_MAGIC + bytes(range(100))
        spec = {"name": "buvimgs.zip", "size": len(content), "id": "example"}
        first = Response(content[:40], 0, len(content))
        first.headers["Content-Range"] = "bytes 0-{}/{}".format(len(content) - 1, len(content))
        second = Response(content[40:], 40, len(content))
        with tempfile.TemporaryDirectory() as tmp:
            destination = download.Destination(tmp)
            with patch.object(download, "urlopen", side_effect=[first, second]) as network:
                with patch.object(destination, "report"), patch.object(download.time, "sleep"):
                    download.transfer_file(destination, spec, {})
            self.assertEqual((Path(tmp) / spec["name"]).read_bytes(), content)
            request = network.call_args_list[1].args[0]
            self.assertEqual(request.get_header("Range"), "bytes=40-103")

    def test_verification_checks_crc_and_split_lists(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "tsm_train.txt"
            train.write_text("buvimgs/benign/video1 30 0\n", encoding="utf-8")
            val = root / "tsm_val.txt"
            val.write_text("buvimgs/malignant/video2 20 1\n", encoding="utf-8")
            archive = root / "buvimgs.zip"
            image = b"test frame payload"
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as handle:
                handle.writestr("buvimgs/benign/video1/0.png", image)
            specs = tuple({"name": name, "size": (root / name).stat().st_size}
                          for name in (train.name, val.name, archive.name))
            with patch.object(download, "FILES", specs):
                verified = download.verify_saved(root)
                self.assertEqual(verified[archive.name]["frames"], 1)
                self.assertEqual(verified[train.name]["rows"], 1)
                raw = archive.read_bytes()
                archive.write_bytes(raw.replace(image, b"FAIL frame payload"))
                with self.assertRaises((ValueError, zipfile.BadZipFile)):
                    download.verify_saved(root)

    def test_partial_html_does_not_become_an_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            part = Path(tmp) / "buvimgs.zip.part"
            part.write_bytes(b"<html>Download denied</html>")
            with patch.object(download, "urlopen") as network:
                with self.assertRaises(ValueError):
                    download.transfer_file(download.Destination(tmp), download.FILES[-1], {})
            network.assert_not_called()
            self.assertTrue(part.exists())


if __name__ == "__main__":
    unittest.main()
