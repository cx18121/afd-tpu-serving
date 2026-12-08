import dataclasses
import logging
import os

logger = logging.getLogger("afd_tpu")
_REGISTERED = False
_ROLE_PATCHED = False


def _enabled() -> bool:
    return os.environ.get("AFD_ROLE_SPLIT") == "1"


def register() -> None:
    global _REGISTERED
    if _REGISTERED or not _enabled():
        return
    _REGISTERED = True
    from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig

    original_make = FusedMoEParallelConfig.make

    def make(*args, **kwargs):
        config = original_make(*args, **kwargs)
        if not config.use_ep:
            return config
        from vllm.distributed.parallel_state import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        _patch_attention_role()
        return dataclasses.replace(config, ep_size=tp_size, ep_rank=tp_rank)

    FusedMoEParallelConfig.make = staticmethod(make)
    logger.warning("AFD role split enabled (pid %d)", os.getpid())


def _patch_attention_role() -> None:
    global _ROLE_PATCHED
    if _ROLE_PATCHED:
        return
    _ROLE_PATCHED = True
    import torch
    from vllm_torchtpu.layers.adapter import moe_routing

    attn_dp_rank = int(os.environ.get("AFD_ATTN_DP_RANK", "0"))
    original = moe_routing.register_experts_start_buffer

    def register_experts_start_buffer(layer, *, device):
        original(layer, device=device)
        if getattr(layer, "_experts_start", None) is None:
            return
        from vllm.distributed.parallel_state import (
            get_dp_group,
            get_tensor_model_parallel_rank,
        )

        dp_rank = get_dp_group().rank_in_group
        role = "attention" if dp_rank == attn_dp_rank else "expert"
        if role == "attention":
            layer.register_buffer(
                "_experts_start",
                torch.tensor(layer.global_num_experts, dtype=torch.int32, device=device),
                persistent=False,
            )
        if not getattr(register_experts_start_buffer, "logged", False):
            register_experts_start_buffer.logged = True
            cfg = layer.moe_config
            logger.warning(
                "AFD role=%s dp_rank=%d tp_rank=%d ep_size=%d ep_rank=%d "
                "local_experts=%d experts_start=%d",
                role, dp_rank, get_tensor_model_parallel_rank(), cfg.ep_size,
                cfg.moe_parallel_config.ep_rank, layer.w13_weight.shape[0],
                int(layer._experts_start.item()),
            )

    moe_routing.register_experts_start_buffer = register_experts_start_buffer
