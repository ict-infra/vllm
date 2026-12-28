# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Exercise the QSA owner and both side caches without loading model weights."""

from types import SimpleNamespace

import pytest
import torch

from vllm.forward_context import override_forward_context
from vllm.models.qwen4_exp.common import qsa_eager
from vllm.models.qwen4_exp.nvidia import model
from vllm.models.qwen4_exp.nvidia.indexer_qsa import QSAIndexer
from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAFlashAttentionImpl
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    current_platform.device_name != "mcpu", reason="requires MCPU"
)


@pytest.mark.parametrize("compiled", [False, True])
def test_qsa_mcpu_crosses_selection_budget(compiled):
    pytest.importorskip("torch_xcpu")
    if not hasattr(torch.ops.torch_xcpu, "qwen4_qsa_sparse"):
        pytest.skip("requires native QSA operators")

    # Use a small budget so the second chunk both closes a split group and
    # evicts an earlier group. Identity transforms isolate the cache protocol.
    indexer = QSAIndexer.__new__(QSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.index_n_heads = indexer.index_kv_heads = 1
    indexer.index_head_dim = 128
    indexer.indexer_dtype = torch.bfloat16
    indexer.token_topk = 8
    indexer.compress_ratio = 4
    indexer.native_qsa = True
    indexer.q_layernorm = indexer.k_layernorm = torch.nn.Identity()
    indexer._apply_eager_norm_rope = lambda norm, positions, x: x

    def zeros(*shape):
        return torch.zeros(*shape, dtype=torch.bfloat16, device="mcpu")

    indexer.raw_key_cache = SimpleNamespace(prefix="raw", key_cache=zeros(1, 4, 1, 128))
    indexer.compressed_key_cache = SimpleNamespace(
        prefix="compressed", kv_cache=zeros(1, 4, 1, 128)
    )
    impl = Qwen4ExpQSAFlashAttentionImpl.__new__(Qwen4ExpQSAFlashAttentionImpl)
    impl.use_eager_qsa = True
    impl.scale = 1 / 16
    impl.head_size = 256
    owner = SimpleNamespace(
        impl=impl,
        indexer=indexer,
        layer_name="main",
        head_dim=256,
        use_mcpu_compiled_qsa=compiled,
        skip_qsa_indexer=False,
        xthd_qsa_budget=8,
        native_sparse_qsa=True,
        kv_cache=zeros(1, 1, 16, 512),
        topk_indices_buffer=torch.empty(16, 12, dtype=torch.int32, device="mcpu"),
    )
    run = model.Qwen4ExpQSAAttention._run_qsa
    if compiled:
        run = torch.compile(run, backend="eager", fullgraph=True)
    rng = torch.Generator(device="cpu").manual_seed(91)
    kv = torch.randn(1, 16, 1, 512, device="cpu", generator=rng).bfloat16()
    for start, end in [(0, 6), (6, 12), (12, 13)]:
        n = end - start
        pos = torch.arange(start, end, device="cpu")
        positions = pos.to("mcpu")
        table = torch.zeros(1, 1, dtype=torch.int32, device="mcpu")
        req = torch.zeros(n, dtype=torch.int32, device="mcpu")
        shared = dict(
            num_actual_tokens=n,
            block_table=table,
            token_to_req=req,
            logical_positions=positions,
            num_decodes=0,
            num_decode_tokens=0,
            num_prefills=1,
            num_prefill_tokens=n,
            decode_query_len=1,
            query_start_loc=torch.tensor([0, n], dtype=torch.int32, device="mcpu"),
        )
        raw = SimpleNamespace(
            **shared, slot_mapping=torch.where(pos >= end - 4, pos % 4, -1).to("mcpu")
        )
        compressed = SimpleNamespace(
            **shared,
            slot_mapping=torch.where(pos % 4 == 3, pos // 4, -1).to("mcpu"),
            visible_blocks=((pos + 1) // 4).int().to("mcpu"),
        )
        main = SimpleNamespace(**shared, slot_mapping=positions, max_seq_len=end)
        ctx = SimpleNamespace(
            attn_metadata={"raw": raw, "compressed": compressed, "main": main},
            no_compile_layers={"main": owner},
        )
        projected = torch.ones(n, 256, dtype=torch.bfloat16, device="cpu")
        projected[:, 128:] = pos[:, None] + 1
        q = torch.randn(n, 2, 256, device="cpu", generator=rng).bfloat16()
        k, v = kv[0, start:end].to("mcpu").chunk(2, -1)
        output = zeros(n, 2, 256)
        with override_forward_context(ctx):
            run(
                owner,
                projected.to("mcpu"),
                positions,
                q.to("mcpu"),
                k,
                v,
                output,
                zeros(n, 2, 256),
                k,
            )
        expected = torch.empty(n, 12, dtype=torch.int32, device="cpu")
        meta = SimpleNamespace(
            compress_ratio=4,
            token_to_req=req.cpu(),
            block_table=table.cpu(),
            logical_positions=pos,
            visible_blocks=compressed.visible_blocks.cpu(),
        )
        pooled = (
            torch.tensor([2.5, 6.5, 10.5, 14.5], device="cpu")
            .view(1, 4, 1, 1)
            .expand(1, 4, 1, 128)
        )
        qsa_eager.select_tokens(
            projected[:, :128].unsqueeze(1), pooled, meta, 8, expected
        )
        if not compiled:
            torch.testing.assert_close(owner.topk_indices_buffer[:n].cpu(), expected)
        ref = torch.zeros_like(q)
        qsa_eager.sparse_paged_attention(
            q,
            *kv.chunk(2, -1),
            expected,
            table.cpu(),
            req.cpu(),
            impl.scale,
            torch.zeros_like(q),
            ref,
        )
        torch.testing.assert_close(output.cpu(), ref, rtol=0.008, atol=1e-4)
    torch.testing.assert_close(
        indexer.compressed_key_cache.kv_cache.cpu()[:, :3].float(), pooled[:, :3]
    )
