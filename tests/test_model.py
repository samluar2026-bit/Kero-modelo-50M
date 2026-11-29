import torch
from kero_ai.model import KeroConfig, KeroLM


def test_forward_and_loss():
    config = KeroConfig(vocab_size=128, max_seq_len=32, d_model=64,
                        n_layers=2, n_heads=4, d_ff=128, dropout=0.0)
    model = KeroLM(config)
    x = torch.randint(0, 128, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, 128)
    assert loss is not None and torch.isfinite(loss)


def test_rejects_long_sequence():
    config = KeroConfig(vocab_size=64, max_seq_len=8, d_model=32,
                        n_layers=1, n_heads=4, d_ff=64)
    model = KeroLM(config)
    try:
        model(torch.randint(0, 64, (1, 9)))
    except ValueError:
        return
    raise AssertionError("Expected ValueError for overlong input")
