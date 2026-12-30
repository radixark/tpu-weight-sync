# SPDX-License-Identifier: Apache-2.0
"""Warm Raiden staging must fail on every trainer if one rank cannot unbind."""

from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist


def test_warm_unbind_failure_reaches_both_ranks(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("miles")
    from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol

    if not hasattr(WeightTransferProtocol, "create_coordinator"):
        pytest.skip("Miles coordinator support is required")

    from miles.utils import distributed_utils
    from torch.testing._internal.distributed.multi_threaded_pg import ProcessLocalGroup, ThreadLocalWorld

    from tpu_weight_sync.integrations.miles import raiden

    # Give each CPU thread a distinct default process group without opening sockets.
    monkeypatch.setattr(dist.distributed_c10d, "_world", ThreadLocalWorld())
    monkeypatch.setattr(distributed_utils, "get_gloo_group", lambda: dist.group.WORLD)
    monkeypatch.setattr(raiden, "get_gloo_group", lambda: dist.group.WORLD)
    monkeypatch.setattr(raiden, "_sync_accelerator", lambda: None)
    store = dist.HashStore()

    def stage(rank: int) -> None:
        dist.init_process_group(
            "threaded", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=5)
        )
        args = Namespace(
            tpu_sync_parallelism=1,
            tpu_sync_group_size=2,
            tpu_sync_registration_timeout=5,
            tpu_sync_release_staging_hbm=True,
        )
        proto = raiden.UpdateWeightTpuSync(args)
        proto.set_attempt_context({"controller_address": "localhost:1234", "d2h_and_unbind": True})
        proto.begin_sync(2, lambda: iter(()))
        tensor = torch.ones(2, dtype=torch.bfloat16)
        proto._collected_weights = [("w", tensor, None)]
        proto._signature = [("w", (2,), tensor.dtype, None)]
        sync = proto._synchronizer = Mock()
        sync.d2h.return_value.ok.return_value = True
        if rank == 0:
            sync.unbind_weights.side_effect = RuntimeError("injected unbind failure")

        with pytest.raises(distributed_utils.RanksFailedError, match="rank 0: .*injected unbind failure"):
            proto.after_base_weights()
        sync.unbind_weights.assert_called_once_with()
        assert not proto.has_pending_sync
        assert proto.pop_pending_publish_payload() is None

    torch._C._distributed_c10d._set_thread_isolation_mode(True)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            try:
                list(pool.map(stage, (0, 1), timeout=10))
            except BaseException as exc:
                # Wake a peer left in an unmatched collective if the regression returns.
                ProcessLocalGroup.exception_handle(exc)
                raise
    finally:
        ProcessLocalGroup.reset()
        torch._C._distributed_c10d._set_thread_isolation_mode(False)
