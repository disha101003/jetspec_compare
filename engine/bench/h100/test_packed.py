"""Run with PYTHONPATH=. on an H100."""
import torch
from jetspec.engines.jetspec_plus_plus.kernels.passes.jpass_len_attention import attend
from jetspec.engines.jetspec_plus_plus.kernels.row_qkv_cache import qkv_norm_rotary_cache
from jetspec.engines.jetspec_plus_plus.runtime.adaptive_serving import (
    AdaptiveBody, match_branch, packed_branch_mask,
)


def test_selection():
    body = object.__new__(AdaptiveBody)
    body.positions = torch.tensor([1, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8], device='cuda')
    body.anchors = torch.tensor([3, 3, *range(4, 14)], device='cuda')
    body.candidates = torch.arange(84, device='cuda').view(12, 7)
    body.generation = torch.tensor(123, device='cuda')
    body.outcome = torch.empty(11, device='cuda', dtype=torch.long)
    packet = torch.cat((body.positions[:, None], body.anchors[:, None], body.candidates), 1).tolist()
    for pos, token, *_ in packet + [[3, 99], [1, 13], [8, 3]]:
        count, recovery = torch.tensor([pos-1, token], device='cuda')
        index, ids = match_branch(packet, pos, token)
        expected = [pos-1, token, 123, 12 if index is None else index, *(ids or [0]*7)]
        assert body.select_branch(count, recovery).tolist() == expected


def test_attention():
    torch.manual_seed(42)
    cap = 1024
    keys = torch.arange(cap + 92, device='cuda')
    cache = torch.randn(cap + 92, 2, 1, 8, 128, device='cuda', dtype=torch.bfloat16)
    relative = torch.tensor([7, 1, 2, 5, 3, 6, 4, 1, 8, 8, 8, 8], device='cuda')
    def rand(*shape):
        return torch.randn(*shape, device='cuda', dtype=torch.bfloat16)
    q, k, v = rand(84, 6144).split([4096, 1024, 1024], -1)
    args = (q, k, v, rand(128), rand(128), rand(84, 128), rand(84, 128),
            cache, keys, (cap + 8, 84), 1e-6, 1e-6, 32, 8, 128)
    ref = torch.nn.functional.pad(qkv_norm_rotary_cache(*args), (0, 0, 0, 0, 0, 12))
    padded = torch.zeros_like(ref)
    qkv_norm_rotary_cache(*args, output=padded[:84])
    torch.testing.assert_close(padded, ref, atol=0, rtol=0)
    for length in (0, 1, 63, 64, 65, 511, 1024):
        start = torch.tensor([length], device='cuda')
        mask = packed_branch_mask(keys, cap, start, relative)
        def run(query):
            return attend(query, cache, mask, start, groups=1, prefix=cap, scale=128**-.5)
        torch.testing.assert_close(run(padded), run(ref), atol=0, rtol=0)


if __name__ == '__main__':
    test_selection()
    test_attention()
    print('H29 selection and attention passed')
