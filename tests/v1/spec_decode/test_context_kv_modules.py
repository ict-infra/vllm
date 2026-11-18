# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""With `prefill_context_kv_only`, a DFlash-based drafter frees the weights
outside its draft model's `context_kv_modules()`. The context K/V it stores
must not change."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.config import KVTransferConfig, set_current_vllm_config
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode import init_speculator
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

NUM_CONTEXT_TOKENS = 37


def _load_speculator(target: str, draft: str, method: str, k: int):
    vllm_config = EngineArgs(
        model=target,
        speculative_config={
            "method": method,
            "model": draft,
            "num_speculative_tokens": k,
            "prefill_context_kv_only": True,
        },
        kv_transfer_config=KVTransferConfig(
            kv_connector="ExampleConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={"shared_storage_path": "local_storage"},
        ),
        load_format="dummy",
        skip_tokenizer_init=True,
        max_model_len=1024,
        max_num_seqs=8,
        enforce_eager=True,
    ).create_engine_config()
    model_config = vllm_config.model_config
    vocab_size = model_config.get_vocab_size()
    hidden_size = model_config.get_hidden_size()
    device = torch.device("cuda")
    with set_current_vllm_config(vllm_config):
        speculator = init_speculator(vllm_config, device, req_states=None)
        # Drafts share only the embedding and the LM head with the target.
        target_model = nn.Module()
        target_model.model = nn.Module()
        with device:
            target_model.model.embed_tokens = VocabParallelEmbedding(
                vocab_size, hidden_size, params_dtype=model_config.dtype
            )
            target_model.lm_head = ParallelLMHead(
                vocab_size, hidden_size, params_dtype=model_config.dtype
            )
        speculator.load_model(target_model)
    return speculator, target_model


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
@pytest.mark.parametrize(
    ("target", "draft", "method", "k"),
    [
        # DFlashQwen3Model's list, which DSpark, DFlash2 and XPress return too.
        ("Qwen/Qwen3-8B", "z-lab/Qwen3-8B-DFlash-b16", "dflash", 16),
        # A draft model with its own context K/V path and list.
        ("google/gemma-4-12B-it", "deepseek-ai/dspark_gemma4_12b_block7", "dspark", 7),
    ],
)
def test_freeing_keeps_context_kv(dist_init, monkeypatch, target, draft, method, k):
    speculator, target_model = _load_speculator(target, draft, method, k)
    model = speculator.model
    attn_layers = model.model._attn_layers

    def context_kv() -> list[torch.Tensor]:
        written: list[torch.Tensor] = []
        for attn in attn_layers:
            monkeypatch.setattr(
                attn.impl,
                "do_kv_cache_update",
                lambda layer, key, value, kv_cache, slots: written.extend(
                    (key.clone(), value.clone())
                ),
            )
        generator = torch.Generator("cuda").manual_seed(0)
        target_states = torch.randn(
            NUM_CONTEXT_TOKENS,
            model.model.fc.input_size,
            generator=generator,
            device="cuda",
            dtype=speculator.dtype,
        )
        positions = torch.arange(NUM_CONTEXT_TOKENS, device="cuda")
        model.precompute_and_store_context_kv(
            model.combine_hidden_states(target_states), positions, positions
        )
        return written

    with torch.inference_mode():
        before = context_kv()
        speculator.free_unused_weights(target_model)
        assert any(param.numel() == 0 for param in model.parameters())
        after = context_kv()

    assert len(before) == len(after) == 2 * len(attn_layers)
    assert all(torch.equal(b, a) for b, a in zip(before, after))


def test_freeing_keeps_context_kv_and_releases_xcpu_buffers():
    class _FakeLinear(nn.Module):
        def __init__(self, in_features: int, out_features: int, packed: bool):
            super().__init__()
            self.input_size_per_partition = in_features
            self.output_size_per_partition = out_features
            if packed:
                # XCPU dispatch_xcpu_bf16_linear empties `weight` and keeps handle.
                self.weight = nn.Parameter(torch.empty(0), requires_grad=False)
                self._xcpu_bf16_linear = object()
                self.cpu_linear = lambda x, w, b: x
                self._xcpu_raw_weight = torch.zeros(out_features, in_features)
            else:
                self.weight = nn.Parameter(torch.ones(out_features, in_features))

    target_model = nn.Module()
    target_model.embed_tokens = _FakeLinear(8, 16, packed=True)
    target_model.lm_head = _FakeLinear(8, 16, packed=True)

    draft_inner = nn.Module()
    draft_inner.hidden_norm = nn.LayerNorm(8)
    draft_inner.fc = _FakeLinear(16, 8, packed=True)
    draft_inner.attn_stub = nn.Module()
    draft_inner.qkv_proj = _FakeLinear(8, 24, packed=True)
    draft_inner.mlp = _FakeLinear(8, 32, packed=True)
    draft_inner.dense_proj = _FakeLinear(8, 8, packed=False)

    draft_model = nn.Module()
    draft_model.model = draft_inner
    draft_model.embed_tokens = target_model.embed_tokens
    draft_model.lm_head = target_model.lm_head
    draft_model.context_kv_modules = lambda: [
        draft_inner.hidden_norm,
        draft_inner.fc,
        draft_inner.attn_stub,
    ]

    speculator = SimpleNamespace(
        context_kv_only=True,
        _speculator_name="DFlash2",
        model=draft_model,
    )
    DFlashSpeculator.free_unused_weights(speculator, target_model)

    # Context-KV modules and target-shared weights remain intact.
    assert draft_inner.hidden_norm.weight.numel() == 8
    assert draft_inner.fc._xcpu_bf16_linear is not None
    assert target_model.embed_tokens._xcpu_bf16_linear is not None
    assert target_model.lm_head._xcpu_bf16_linear is not None

    # Unused drafter parameters and XCPU packed buffers are released.
    assert draft_inner.dense_proj.weight.numel() == 0
    assert draft_inner.mlp._xcpu_bf16_linear is None
    assert draft_inner.mlp._xcpu_raw_weight is None
    assert not hasattr(draft_inner.mlp, "cpu_linear")
    assert draft_inner.qkv_proj._xcpu_bf16_linear is None
    assert not hasattr(draft_inner.qkv_proj, "cpu_linear")


def test_context_kv_only_propose_uses_zero_spec_steps_for_prepare(monkeypatch):
    """When context_kv_only=True, propose populates context K/V slots using
    0 spec steps (satisfying torch_xcpu's prepare_dflash_inputs checks even
    when max_num_active_seqs > max_num_tokens // (1+K)) and skips drafting."""
    import numpy as np

    import vllm.v1.worker.gpu.spec_decode.dflash.speculator as dflash_mod

    recorded: dict[str, object] = {}

    def fake_prepare(*args):
        recorded["num_query_per_req"] = args[22]
        recorded["num_spec_steps"] = args[23]

    monkeypatch.setattr(dflash_mod, "prepare_dflash_inputs", fake_prepare)
    monkeypatch.setattr(
        dflash_mod,
        "dispatch_cg_and_sync_dp",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not draft")),
    )

    draft_tokens = torch.full((4, 5), -1, dtype=torch.int64)
    spec = SimpleNamespace(
        context_kv_only=True,
        num_query_per_req=6,
        num_speculative_steps=5,
        max_model_len=128,
        hidden_states=torch.zeros(8, 4),
        input_buffers=SimpleNamespace(),
        context_positions=torch.zeros(8, dtype=torch.int64),
        _context_slot_mappings=torch.zeros(1, 8, dtype=torch.int64),
        sample_indices=torch.zeros(20, dtype=torch.int64),
        sample_pos=torch.zeros(20, dtype=torch.int64),
        sample_idx_mapping=torch.zeros(20, dtype=torch.int32),
        temperature=torch.zeros(4),
        seeds=torch.zeros(4, dtype=torch.int64),
        pcp_manager=None,
        draft_kv_cache_group_id=0,
        draft_kv_cache_group_ids=[0],
        block_tables=SimpleNamespace(
            slot_mappings=torch.zeros(1, 8, dtype=torch.int64),
            input_block_tables=[torch.zeros(4, 4, dtype=torch.int32)],
            kernel_block_sizes=[16],
            cp_rank=0,
            cp_interleave=1,
        ),
        dcp_size=1,
        parallel_drafting_token_id=123,
        max_num_reqs=4,
        max_num_tokens=4,
        sample_from_anchor=False,
        draft_tokens=draft_tokens,
        _combine_target_hidden_states=lambda last_h, aux_h: last_h,
        prepare_context_anchor=lambda *a: None,
        _precompute_context_kv=lambda start, end, dummy=False: recorded.update(
            precomputed=(start, end, dummy)
        ),
    )
    input_batch = SimpleNamespace(
        num_reqs=2,
        num_tokens=4,
        seq_lens_cpu_upper_bound=torch.tensor([2, 2], dtype=torch.int32),
        num_scheduled_tokens=np.array([2, 2], dtype=np.int32),
    )
    out = DFlashSpeculator.propose(
        spec,
        input_batch,
        {},
        {},
        torch.ones(4, 4),
        None,
        torch.ones(2, dtype=torch.int32),
        torch.zeros(2, dtype=torch.int32),
        torch.zeros(4, dtype=torch.int64),
        torch.zeros(4, dtype=torch.int64),
        torch.zeros(4),
        torch.zeros(4, dtype=torch.int64),
    )
    assert out.shape == (2, 5)
    assert recorded["num_query_per_req"] == 1
    assert recorded["num_spec_steps"] == 0
    assert recorded["precomputed"] == (0, 4, False)
