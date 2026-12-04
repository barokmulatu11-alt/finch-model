import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from jackdaw.data.token_store import TokenStream
from jackdaw.tokenizer import load_tokenizer
from prepare_f6_v2_bins_kaggle import EXPECTED_TOKENIZER_SHA256, build_split


class TestF6V2BinsRepro(unittest.TestCase):
    def test_build_split_writes_tokenizer_sha256_and_loads_in_token_stream(self):
        tok = load_tokenizer("experiments/tokenizers/finch_chat_v1_4096_f6v2/tokenizer.json")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            out_bin = Path(tmp) / "val.bin"
            build_split(Path("data/finch/f6_v2/val.jsonl"), out_bin, tok, "val")
            stream = TokenStream(out_bin, expected_tokenizer_sha256=EXPECTED_TOKENIZER_SHA256)
            self.assertEqual(len(stream), 1235017)
            with self.assertRaises(ValueError):
                TokenStream(out_bin, expected_tokenizer_sha256="deadbeef")


if __name__ == "__main__":
    unittest.main()
