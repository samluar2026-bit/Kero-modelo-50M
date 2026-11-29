"""Train and load a BPE tokenizer using a local, user-provided text corpus."""
import argparse
from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors


def train_tokenizer(input_path: str, output_path: str, vocab_size: int = 24_000):
    source = Path(input_path)
    if not source.is_file():
        raise FileNotFoundError(f"Corpus not found: {source}")
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train([str(source)], trainer)
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[BOS] $A [EOS]",
        pair="[BOS] $A [EOS] $B:1 [EOS]:1",
        special_tokens=[("[BOS]", tokenizer.token_to_id("[BOS]")),
                        ("[EOS]", tokenizer.token_to_id("[EOS]"))],
    )
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(target))
    return tokenizer


def load_tokenizer(path: str):
    return Tokenizer.from_file(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("train", choices=["train"])
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--vocab-size", type=int, default=24_000)
    args = parser.parse_args()
    train_tokenizer(args.input, args.output, args.vocab_size)
    print(f"Tokenizer saved to {args.output}")


if __name__ == "__main__":
    main()
