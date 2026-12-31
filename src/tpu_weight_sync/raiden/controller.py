# SPDX-License-Identifier: Apache-2.0
"""Trainer-side google/tpu-sync (Raiden) controller and WeightSynchronizer helpers."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any

import torch

from tpu_weight_sync.contracts import ShardBlock
from tpu_weight_sync.raiden.manifest import LocalWeight, full_shape

logger = logging.getLogger(__name__)


def engine_job_name(cell_id: str) -> str:
    return f"engine-{cell_id}"


def unit_id(job_name: str, rank: int | str):
    from tpu_sync.api.common import RaidenId

    return RaidenId(job_name=job_name, job_replica_id=str(rank), data_name="weights")


def controller_module():
    from tpu_sync.rpc import raiden_controller

    return raiden_controller


def new_weight_synchronizer(
    tensors: list[list[torch.Tensor]],
    *,
    parallelism: int,
    bind_ip: str,
    auto_h2d: bool = False,
):
    from tpu_sync.api.torch.weight_synchronizer import WeightSynchronizer

    return WeightSynchronizer(
        tensors,
        local_port=0,
        parallelism=parallelism,
        listener_port=0,
        bind_ip=bind_ip,
        unsafe_skip_buffer_lock=True,
        auto_h2d=auto_h2d,
    )


def pick_data_endpoint(ws: Any, fallback_ip: str, rank: int) -> str:
    try:
        eps = ws.get_local_endpoints()
        endpoints = [ep["endpoint"] for ep in eps if ep.get("endpoint")]
        if endpoints:
            return endpoints[rank % len(endpoints)]
    except Exception:  # noqa: BLE001 - fall back to local_port when NIC list unavailable
        pass
    return f"{fallback_ip}:{ws.local_port}"


def trainer_variable(index: int, name: str, tensor: torch.Tensor, block: ShardBlock | None):
    shape = full_shape(tensor, block)
    if block is None:
        sharding: dict[str, Any] = {"mesh_shape": [1] * len(shape), "sharding_spec": [""] * len(shape)}
    else:
        sharding = {
            "mesh_shape": [block.count if axis == block.dim else 1 for axis in range(len(shape))],
            "sharding_spec": ["fsdp" if axis == block.dim else "" for axis in range(len(shape))],
            "global_shard_indices": [block.index],
        }
    from tpu_sync.rpc import raiden_service_pb2

    return raiden_service_pb2.VariableMetadataProto(
        name=name,
        shape=shape,
        layout=list(range(len(shape) - 1, -1, -1)),
        item_size=tensor.element_size(),
        layer_idx=index,
        **sharding,
    )


def wait_for_registration(controller: Any, units: list[Any], *, timeout_s: float = 120.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while True:
        registered = controller.get_registered_units()
        missing = [unit for unit in units if unit not in registered]
        if not missing:
            return
        if time.perf_counter() > deadline:
            raise TimeoutError(f"[tpu-sync] units never registered with controller: {missing}")
        time.sleep(0.1)


def register_trainer_weights(
    *,
    controller_address: str,
    rank: int,
    local_weights: list[LocalWeight],
    synchronizer: Any,
    bind_ip: str,
) -> None:
    fsdp_size = max([1] + [block.count for _, _, block in local_weights if block is not None])
    data_addr = pick_data_endpoint(synchronizer, bind_ip, rank)
    controller_module().RaidenControllerClientFacade(
        controller_address, name_resolver=None
    ).register_work_unit(
        unit_id("trainer", rank),
        [data_addr],
        f"{bind_ip}:{synchronizer.listener_port}",
        mesh_shape=[fsdp_size, 1],
        variables=[
            trainer_variable(i, name, tensor, block) for i, (name, tensor, block) in enumerate(local_weights)
        ],
        mesh_axes=["fsdp", "tp"],
    )


class RaidenTransferController:
    """Owner of an in-process RaidenController and its RPC server."""

    def __init__(self, *, bind_ip: str) -> None:
        module = controller_module()
        self._lock = threading.Lock()
        self._controller = module.RaidenController(port=0)
        self._server = module.RaidenControllerServer(self._controller)
        port = self._server.start()
        self.address = f"{bind_ip}:{port}"
        logger.info("[tpu-sync] RaidenController started at %s", self.address)

    def _require_controller(self) -> Any:
        with self._lock:
            controller = self._controller
        if controller is None:
            raise RuntimeError("[tpu-sync] RaidenTransferController has been stopped")
        return controller

    @staticmethod
    def _transfer_units(src_ranks: int, dst_units_by_cell: dict[str, int]) -> tuple[list[Any], list[Any]]:
        src_units = [unit_id("trainer", rank) for rank in range(src_ranks)]
        dst_units = [
            unit_id(engine_job_name(cell_id), rank)
            for cell_id, tp_size in dst_units_by_cell.items()
            for rank in range(tp_size)
        ]
        return src_units, dst_units

    def wait_registered(
        self,
        *,
        src_ranks: int,
        dst_units_by_cell: dict[str, int],
        timeout_s: float,
    ) -> None:
        controller = self._require_controller()
        src_units, dst_units = self._transfer_units(src_ranks, dst_units_by_cell)
        wait_for_registration(controller, src_units + dst_units, timeout_s=timeout_s)

    def transfer(
        self,
        *,
        src_ranks: int,
        dst_units_by_cell: dict[str, int],
        sync_uuid: int,
        parallelism: int,
        group_size: int,
        timeout_s: float,
        skip_d2h: bool = False,
    ) -> None:
        controller = self._require_controller()
        deadline = time.monotonic() + timeout_s
        src_units, dst_units = self._transfer_units(src_ranks, dst_units_by_cell)
        extra: dict[str, Any] = {"skip_d2h": True} if skip_d2h else {}
        transfer = controller.start_transfer(
            src_units=src_units,
            dst_units=dst_units,
            dst_mem_type=controller_module().RaidenMemoryType.DRAM,
            use_block_chunks=True,
            is_sender=True,
            expected_block_count=0,
            parallelism=parallelism,
            group_size=group_size,
            uuid=sync_uuid,
            req_id=f"miles-{sync_uuid}-{time.time_ns()}",
            **extra,
        )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"[tpu-sync] sync#{sync_uuid} start_transfer exceeded its {timeout_s:.3g}s timeout"
            )
        asyncio.run(asyncio.wait_for(transfer.wait(), timeout=remaining))

    def wait_and_transfer(
        self,
        *,
        src_ranks: int,
        dst_units_by_cell: dict[str, int],
        sync_uuid: int,
        parallelism: int,
        group_size: int,
        registration_timeout_s: float,
        transfer_timeout_s: float,
        skip_d2h: bool = False,
    ) -> None:
        self.wait_registered(
            src_ranks=src_ranks,
            dst_units_by_cell=dst_units_by_cell,
            timeout_s=registration_timeout_s,
        )
        self.transfer(
            src_ranks=src_ranks,
            dst_units_by_cell=dst_units_by_cell,
            sync_uuid=sync_uuid,
            parallelism=parallelism,
            group_size=group_size,
            timeout_s=transfer_timeout_s,
            skip_d2h=skip_d2h,
        )

    def stop(self) -> None:
        """Stop the controller RPC server (idempotent)."""
        with self._lock:
            server, self._server = self._server, None
            self._controller = None
        if server is not None:
            server.stop()
