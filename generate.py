"""Generate text from a trained Kero checkpoint."""
import argparse
import torch
from kero_ai.model import KeroConfig, KeroLM
from kero_ai.tokenizer import load_tokenizer


@torch.no_grad()
def generate(model, input_ids, max_new_tokens=100, temperature=0.8, top_k=40):
    model.eval()
    for _ in range(max_new_tokens):
        context = input_ids[:, -model.config.max_seq_len:]
        logits, _ = model(context)
        logits = logits[:, -1, :] / max(temperature, 1e-5)
        if top_k:
            values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < values[:, [-1]]] = -float("inf")
        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        input_ids = torch.cat((input_ids, next_id), dim=1)
    return input_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(args.checkpoint, map_location=device)
    config = KeroConfig(**state["config"])
    model = KeroLM(config).to(device)
    model.load_state_dict(state["model"])
    tokenizer = load_tokenizer(args.tokenizer)
    prompt_ids = tokenizer.encode(args.prompt).ids
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output = generate(model, input_ids, args.max_new_tokens)
    print(tokenizer.decode(output[0].tolist()))
    

if __name__ == "__main__":
    main()
