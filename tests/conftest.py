import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

WORDS = (
    "the a of graph node summary paper model results method data we show that this section "
    "introduction experiments conclusion attention network text level tree root group child"
).split()


@pytest.fixture
def tiny_tokenizer():
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    for w in WORDS + [".", ","]:
        vocab.setdefault(w, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>")
    return fast


@pytest.fixture
def tiny_cfg():
    from grasp.config import GraspConfig

    cfg = GraspConfig()
    cfg.gnn.in_dim = cfg.gnn.dim = 32
    cfg.gnn.heads = 4
    cfg.gnn.layers = 2
    cfg.boundary.hidden = 16
    cfg.decoder.prefix_len = 4
    cfg.decoder.max_input_tokens = 120
    cfg.decoder.max_target_tokens = 20
    cfg.decoder.num_beams = 1
    cfg.decoder.max_new_tokens = 6
    cfg.decoder.min_new_tokens = 2
    cfg.decoder.no_repeat_ngram_size = 0
    cfg.boundary.max_group_tokens = 100
    cfg.device = "cpu"
    cfg.train.mixed_precision = False
    return cfg


@pytest.fixture
def tiny_model(tiny_cfg, tiny_tokenizer):
    from transformers import BartConfig, BartForConditionalGeneration

    from grasp.model import GraspModel

    torch.manual_seed(0)
    bcfg = BartConfig(
        vocab_size=len(tiny_tokenizer), d_model=24, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32,
        max_position_embeddings=160, pad_token_id=1, bos_token_id=0, eos_token_id=2,
        decoder_start_token_id=2, forced_bos_token_id=None, forced_eos_token_id=2,
    )
    return GraspModel(tiny_cfg, BartForConditionalGeneration(bcfg))


def make_text(n_paras: int = 12, seed: int = 0) -> str:
    import random

    rng = random.Random(seed)
    return "\n\n".join(" ".join(rng.choice(WORDS) for _ in range(rng.randint(8, 25))) + " ." for _ in range(n_paras))
