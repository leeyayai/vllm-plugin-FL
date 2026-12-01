import torch

from vllm_fl.dispatch.backends.vendor.metax.patches import topk_topp_sampler as sampler


def test_top_k_only_uses_device_threshold_without_item(monkeypatch):
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0], [4.0, 3.0, 2.0, 1.0]])
    k = torch.tensor([2, 4])

    def fail_item(self):
        raise AssertionError("top-k must not transfer k to the host")

    monkeypatch.setattr(torch.Tensor, "item", fail_item)
    result = sampler._apply_top_k_only(logits, k)

    torch.testing.assert_close(
        result,
        torch.tensor([[4.0, 3.0, -float("inf"), -float("inf")],
                      [4.0, 3.0, 2.0, 1.0]]),
    )


def test_mixed_top_k_top_p_uses_reference_fallback(monkeypatch):
    logits = torch.tensor([[4.0, 3.0, 2.0]])
    k = torch.tensor([2])
    p = torch.tensor([0.8])
    calls = []

    def fallback(input_logits, input_k, input_p):
        calls.append((input_logits, input_k, input_p))
        return input_logits

    monkeypatch.setattr(sampler.topk_topp_sampler, "apply_top_k_top_p_pytorch", fallback)
    assert sampler._apply_top_k_top_p_metax(logits, k, p) is logits
    assert calls == [(logits, k, p)]