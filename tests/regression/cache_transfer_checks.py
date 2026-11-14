"""Offline byte-range integrity tests; no server connection or training."""
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'assets'))
from download_local_training_cache import copy_exact,local_target


class CacheTransferChecks(unittest.TestCase):
    def test_exact_stream(self):
        payload=b'x'*(5*1024**2+7)
        out=io.BytesIO();sizes=[]
        copy_exact(io.BytesIO(payload),out,len(payload),lambda block:sizes.append(len(block)))
        self.assertEqual(out.getvalue(),payload)
        self.assertLessEqual(max(sizes),4*1024**2)

    def test_short_stream_keeps_valid_prefix(self):
        out=io.BytesIO()
        with self.assertRaises(EOFError):copy_exact(io.BytesIO(b'abc'),out,5)
        out.seek(0,2)
        copy_exact(io.BytesIO(b'de'),out,2)
        self.assertEqual(out.getvalue(),b'abcde')

    def test_extra_data_is_rejected(self):
        with self.assertRaises(RuntimeError):copy_exact(io.BytesIO(b'abcd'),io.BytesIO(),3)

    def test_paths_cannot_escape(self):
        for name in ('../bad','/bad','C:/bad','train/../../bad','train\\bad'):
            with self.assertRaises(ValueError):local_target(name)


if __name__=='__main__':unittest.main()
