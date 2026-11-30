#!/usr/bin/env python3
"""Numerical equivalence check for prefill_cu_seqlens_k:
old (.tolist() D2H sync) vs new (pure-device F.pad + cumsum).
"""

import torch


def old_cu_seqlens_k(prefill_seq_lens: torch.Tensor) -> torch.Tensor:
    return torch.tensor(
        [0] + prefill_seq_lens.tolist(),
        device=prefill_seq_lens.device,
        dtype=torch.int32,
    ).cumsum(dim=0, dtype=torch.int32)


def new_cu_seqlens_k(prefill_seq_lens: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.pad(
        prefill_seq_lens.cumsum(dim=0, dtype=torch.int32),
        (1, 0),
        value=0,
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running prefill_cu_seqlens_k equivalence checks on device={device}")

    cases = [
        ("single_prefill_2048", torch.tensor([2048], dtype=torch.int32, device=device)),
        ("single_prefill_16k", torch.tensor([16384], dtype=torch.int32, device=device)),
        ("single_prefill_128k", torch.tensor([131072], dtype=torch.int32, device=device)),
        (
            "mixed_slice_non_zero_offset",
            torch.tensor([4221, 4218, 4216, 3972, 2048], dtype=torch.int32, device=device)[3:],
        ),
        (
            "batch_64_random",
            torch.randint(1, 17408, (64,), dtype=torch.int32, device=device),
        ),
        (
            "int64_input_cast",
            torch.tensor([1024, 4096, 16384], dtype=torch.int64, device=device),
        ),
    ]

    for name, seq_lens in cases:
        ref = old_cu_seqlens_k(seq_lens)
        got = new_cu_seqlens_k(seq_lens)
        assert ref.shape == got.shape, f"{name}: shape mismatch {ref.shape} vs {got.shape}"
        assert ref.dtype == got.dtype == torch.int32, f"{name}: dtype mismatch {ref.dtype} vs {got.dtype}"
        assert ref.device == got.device, f"{name}: device mismatch {ref.device} vs {got.device}"
        assert got.is_contiguous(), f"{name}: output is not contiguous"
        assert torch.equal(ref, got), f"{name}: value mismatch\nref={ref}\ngot={got}"
        print(f"  [PASS] {name}: shape={tuple(got.shape)}, dtype={got.dtype}")

    print("ALL_EQUIVALENCE_CHECKS_PASSED")


if __name__ == "__main__":
    main()
