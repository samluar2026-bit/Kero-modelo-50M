"""Train Kero from random initialization on a local plain-text corpus."""
import argparse
from pathlib import Path
import torch
from kero_ai.model import KeroConfig, KeroLM
from kero_ai.tokenizer import load_tokenizer


def get_batch(tokens, batch_size, seq_len, device):
    if len(tokens) <= seq_len + 1:
        raise ValueError("Corpus is too small for the configured sequence length.")
    starts = torch.randint(0, len(tokens) - seq_len - 1, (batch_size,))
    x = torch.stack([tokens[i:i + seq_len] for i in starts])
    y = torch.stack([tokens[i + 1:i + seq_len + 1] for i in starts])
    return x.to(device), y.to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = load_tokenizer(args.tokenizer)
    text = Path(args.data).read_text(encoding="utf-8")
    ids = tokenizer.encode(text).ids
    tokens = torch.tensor(ids, dtype=torch.long)
    if len(tokens) < args.seq_len + 2:
        raise ValueError("Add more permitted training text or reduce --seq-len.")

    config = KeroConfig(vocab_size=tokenizer.get_vocab_size())
    model = KeroLM(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    start_step = 0
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "latest.pt"

    if args.resume and checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = state["step"]

    model.train()
    for step in range(start_step, start_step + args.steps):
        x, y = get_batch(tokens, args.batch_size, args.seq_len, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (step + 1) % 10 == 0:
            print(f"step {step + 1}: loss={loss.item():.4f}")
        if (step + 1) % 100 == 0 or step + 1 == start_step + args.steps:
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": config.__dict__,
                "step": step + 1,
            }, checkpoint_path)
            print(f"Checkpoint saved: {checkpoint_path}")


if __name__ == "__main__":
    main()
