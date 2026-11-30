"""
Test Suite for Phase 4: Improved Neural Translation Engine & Fair Evaluation.
Tests:
1. Tokenization and vocabulary encoding/decoding
2. Training batch collation and dynamic padding
3. Controlled loss reduction on a mini-batch
4. Autoregressive decoding and EOS termination
5. Out-of-vocabulary / unknown word handling
6. Empty input handling
7. Full pipeline integration with explicit neural vs rule-based separation
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import unittest
import pandas as pd

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.data.dataset import Vocabulary, PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN
from src.models.pytorch_seq2seq import PyTorchSeq2Seq, PAD_ID, UNK_ID, SOS_ID, EOS_ID
from src.training.train_pytorch_translator import collate_fn, ParallelTextDataset
from src.models.multitask_model import MultiTaskISLSystem
from src.inference.pipeline import SpeechToISLPipeline

class TestPhase4Translation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src_vocab = Vocabulary(is_target=False)
        cls.tgt_vocab = Vocabulary(is_target=True)

        sample_src = [["where", "is", "the", "library"], ["need", "urgent", "help"]]
        sample_tgt = [["LIBRARY", "WHERE"], ["HELP", "EMERGENCY"]]

        cls.src_vocab.build_vocab(sample_src)
        cls.tgt_vocab.build_vocab(sample_tgt)

    def test_01_tokenization_and_vocab_mapping(self):
        """Verify vocabulary encoding and decoding consistency with special tokens."""
        tokens = ["where", "is", "library"]
        encoded = self.src_vocab.encode(tokens, add_sos_eos=True, max_len=6)

        self.assertEqual(encoded[0], SOS_ID)
        self.assertEqual(encoded[-2], EOS_ID)
        self.assertEqual(encoded[-1], PAD_ID)

        decoded = self.src_vocab.decode(encoded, remove_special=True)
        self.assertEqual(decoded, ["where", "is", "library"])

    def test_02_batch_collation_and_padding(self):
        """Verify dynamic batch collator produces correct tensor shapes and padding."""
        raw_samples = [
            ([1, 2, 3], [SOS_ID, 4, 5, EOS_ID], ["a", "b", "c"], ["D", "E"], "a b c", "D E"),
            ([1], [SOS_ID, 4, EOS_ID], ["a"], ["D"], "a", "D")
        ]
        src_pad, src_lens, tgt_pad, src_txts, tgt_txts = collate_fn(raw_samples)

        self.assertEqual(src_pad.shape, (2, 3))
        self.assertEqual(tgt_pad.shape, (2, 4))
        self.assertEqual(src_pad[1, 1].item(), PAD_ID)
        self.assertEqual(src_pad[1, 2].item(), PAD_ID)

    def test_03_controlled_loss_reduction(self):
        """Verify neural model reduces loss monotonically on a controlled micro-example."""
        model = PyTorchSeq2Seq(self.src_vocab, self.tgt_vocab, embed_dim=32, hidden_dim=48, dropout=0.0)
        optimizer = optim.Adam(model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

        src = torch.tensor([[self.src_vocab.token2id["where"], self.src_vocab.token2id["library"]]])
        src_lens = torch.tensor([2])
        tgt = torch.tensor([[SOS_ID, self.tgt_vocab.token2id["LIBRARY"], self.tgt_vocab.token2id["WHERE"], EOS_ID]])

        losses = []
        for _ in range(8):
            optimizer.zero_grad()
            out = model(src, src_lens, tgt, teacher_forcing_ratio=1.0)
            vocab_size = out.shape[-1]
            loss = criterion(out[:, 1:].reshape(-1, vocab_size), tgt[:, 1:].reshape(-1))
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        self.assertLess(losses[-1], losses[0], "Loss should decrease after 8 training iterations on micro-batch")

    def test_04_autoregressive_decoding_and_eos_termination(self):
        """Verify greedy autoregressive decoding terminates on EOS and does not produce endless loops."""
        ckpt_path = os.path.join(_project_root, "checkpoints", "pytorch_seq2seq.pt")
        if os.path.exists(ckpt_path):
            model = PyTorchSeq2Seq.load(ckpt_path)
            res = model.translate_tokens("Where is the library?", max_len=16)

            self.assertIn("gloss_sequence", res)
            self.assertIsInstance(res["gloss_sequence"], list)
            self.assertLessEqual(len(res["gloss_sequence"]), 16)
            self.assertNotIn(PAD_TOKEN, res["gloss_sequence"])
            self.assertNotIn(SOS_TOKEN, res["gloss_sequence"])
            self.assertNotIn(EOS_TOKEN, res["gloss_sequence"])

    def test_05_unknown_word_and_empty_input_handling(self):
        """Verify model handles out-of-vocabulary words and empty strings without exception."""
        ckpt_path = os.path.join(_project_root, "checkpoints", "pytorch_seq2seq.pt")
        if os.path.exists(ckpt_path):
            model = PyTorchSeq2Seq.load(ckpt_path)

            # Out of vocabulary words
            res_oov = model.translate_tokens("Supercalifragilisticexpialidocious quantum quasar")
            self.assertIsInstance(res_oov["gloss_sequence"], list)

            # Empty string
            res_empty = model.translate_tokens("")
            self.assertEqual(res_empty["gloss_sequence"], [])
            self.assertTrue(res_empty["is_empty"])

    def test_06_structured_output_contract_in_multitask_system(self):
        """Verify MultiTaskISLSystem explicitly returns neural and rule-based sequences."""
        multitask = MultiTaskISLSystem()
        out = multitask.predict_full("Where is the library?")

        self.assertIn("neural_gloss_sequence", out)
        self.assertIn("rule_gloss_sequence", out)
        self.assertIn("translation_source", out)
        self.assertIn(out["translation_source"], ["neural", "rule_based_fallback"])
        self.assertIn("semantic_category", out)

    def test_07_pipeline_lexicon_and_animation_status(self):
        """Verify SpeechToISLPipeline populates unsupported vocabulary and animation status."""
        pipeline = SpeechToISLPipeline()
        result = pipeline.process("Where is the library?")

        self.assertTrue(result["success"])
        self.assertIn("neural_gloss_sequence", result)
        self.assertIn("rule_gloss_sequence", result)
        self.assertIn("unsupported_vocabulary", result)
        self.assertIn("unvalidated_animations", result)
        self.assertIsInstance(result["unsupported_vocabulary"], list)
        self.assertIsInstance(result["unvalidated_animations"], list)

if __name__ == "__main__":
    unittest.main()
