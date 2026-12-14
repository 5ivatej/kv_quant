"""CPU regressions for the archived-trace audit and follow-up request setup."""

from argparse import Namespace
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from gen import load_prefixes, prepare_output, sample_seed
from trace_audit import first_event, process, repetition_windows
from trace_io import read_jsonl


class FollowupTests(unittest.TestCase):
    def test_online_detector_can_fire_even_if_repetition_recovers(self):
        trace = [1] * 8 + list(range(20, 32))
        first, historical = repetition_windows(trace, window=8, stride=2, ngram=2)
        self.assertEqual(first, 8)
        self.assertIsNone(historical)
        self.assertEqual(repetition_windows([1] * 10, window=8, stride=2, ngram=2), (8, 0))

    def test_cap_scoring_and_open_think_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory, "int3.jsonl")
            common = dict(model="test", mode="int3", id="q1", task="aime24", type="math", answer="7",
                          token_ids=[1] * 2048, n_tokens=2048)
            data = [
                dict(common, sample=0, finish_reason="length", text=r"</think>\boxed{7}"),
                dict(common, sample=1, finish_reason="stop", text="Never closed the thinking block"),
            ]
            with gzip.open(base.with_suffix(".jsonl.gz"), "wt") as destination:
                for row in data:
                    destination.write(json.dumps(row) + "\n")
            self.assertEqual(list(read_jsonl(base)), data)
            capped, stopped = list(process(base, default_cap=2048))
            self.assertTrue(capped["parsed_correct"])
            self.assertFalse(capped["correct"])
            self.assertTrue(capped["tail_loop"])
            self.assertFalse(capped["historical_loop"])
            self.assertTrue(stopped["historical_loop"])
            self.assertFalse(stopped["tail_loop"])
            self.assertEqual(stopped["outcome"], "unparsed_finish")
            self.assertEqual(first_event(stopped), (2048, "loop"))

    def test_prefix_eligibility_and_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "bf16.jsonl")
            common = dict(model="test", mode="bf16", id="q1", task="aime24", answer="7", prompt_len=22)
            source.write_text("".join(json.dumps(dict(common, sample=i, n_tokens=len(tokens),
                                                      token_ids=tokens)) + "\n"
                                      for i, tokens in enumerate(([4, 5, 6], [4, 5]))))
            args = Namespace(prefix_traces=source, prefix_len=2)
            self.assertEqual(load_prefixes(args, [common]), {("q1", 0): ([4, 5], 22, None)})
            self.assertNotEqual(sample_seed("q1", 0, 2), sample_seed("q1", 0, 4))
            self.assertNotEqual(sample_seed("q1", 0, 2), sample_seed("q1", 0))

    def test_resume_rejects_configuration_changes_and_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "trial.jsonl")
            config = {"mode": "int3_skipk0"}
            expected = {("q1", 0)}
            self.assertEqual(prepare_output(path, config, expected), set())
            line = json.dumps(dict(mode=config["mode"], id="q1", sample=0)) + "\n"
            path.write_text(line)
            self.assertEqual(prepare_output(path, config, expected), expected)
            with self.assertRaises(ValueError):
                prepare_output(path, {"mode": "int3_skipv0"}, expected)
            path.write_text(line * 2)
            with self.assertRaises(ValueError):
                prepare_output(path, config, expected)


if __name__ == "__main__":
    unittest.main()
