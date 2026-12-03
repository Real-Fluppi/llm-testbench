"""Build a tiny randomly initialised GPT-2 + BPE tokenizer locally (no network). For offline tests only."""
import sys

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

out = sys.argv[1] if len(sys.argv) > 1 else "tiny-model"
corpus = ["the quick brown fox jumps over the lazy dog", "question : what is two plus two ? answer : four",
          "def add ( a , b ) : return a + b", "#### 1 2 3 4 5 6 7 8 9 0"] * 50
tok = Tokenizer(models.BPE(unk_token="<unk>"))
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=320, special_tokens=["<unk>", "<|endoftext|>"],
                                                    initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", eos_token="<|endoftext|>",
                                 bos_token="<|endoftext|>", pad_token="<|endoftext|>", model_max_length=1024)
cfg = GPT2Config(vocab_size=len(hf_tok), n_positions=1024, n_embd=32, n_layer=1, n_head=2,
                 bos_token_id=hf_tok.eos_token_id, eos_token_id=hf_tok.eos_token_id)
GPT2LMHeadModel(cfg).save_pretrained(out)
hf_tok.save_pretrained(out)
print(out)
