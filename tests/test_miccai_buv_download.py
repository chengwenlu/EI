"""Check serial handoff and 7z header integrity without downloading a dataset."""

import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
from zlib import crc32

import download_miccai_buv as download


class BuvDownloadTests(unittest.TestCase):
    def test_waits_through_transfer_and_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'download_status.json'
            path.write_text(json.dumps({'status': 'downloading'}))
            transitions = iter(('verifying', 'completed'))
            reports = []

            def advance(_):
                path.write_text(json.dumps({'status': next(transitions)}))

            with patch.object(download.time, 'sleep', side_effect=advance) as sleep:
                with patch.object(download, 'open_range') as network:
                    download.wait_for_dependency(path, 30, lambda *args: reports.append(args))
            self.assertEqual(reports, [('waiting_for_dependency', 'downloading'),
                                       ('waiting_for_dependency', 'verifying')])
            self.assertEqual(sleep.call_count, 2)
            network.assert_not_called()

    def test_failed_upstream_blocks_until_recovered(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'download_status.json'
            path.write_text(json.dumps({'status': 'failed'}))
            reports = []
            with patch.object(download.time, 'sleep', side_effect=RuntimeError('test stop')):
                with self.assertRaisesRegex(RuntimeError, 'test stop'):
                    download.wait_for_dependency(path, 30, lambda *args: reports.append(args))
            self.assertEqual(reports, [('blocked', 'failed')])

    def test_already_completed_does_not_sleep(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'download_status.json'
            path.write_text(json.dumps({'status': 'completed'}))
            with patch.object(download.time, 'sleep') as sleep:
                download.wait_for_dependency(path, 30, lambda *args: self.fail('Unexpected wait'))
            sleep.assert_not_called()

    def test_missing_status_is_waited_for(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'missing.json'
            reports = []
            with patch.object(download.time, 'sleep', side_effect=RuntimeError('test stop')):
                with self.assertRaisesRegex(RuntimeError, 'test stop'):
                    download.wait_for_dependency(path, 30, lambda *args: reports.append(args))
            self.assertEqual(reports, [('waiting_for_dependency', 'missing')])

    def test_header_crc_checks_reject_modified_archive(self):
        end = b'example end header'
        start = struct.pack('<QQI', 0, len(end), crc32(end))
        header = download.SIGNATURE + b'\x00\x04' + struct.pack('<I', crc32(start)) + start
        content = header + end
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sample.7z'
            path.write_bytes(content)
            with patch.object(download, 'SIZE', len(content)):
                download.verify_archive_header(path)
                path.write_bytes(content[:-1] + b'!')
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    download.verify_archive_header(path)


if __name__ == '__main__':
    unittest.main()
