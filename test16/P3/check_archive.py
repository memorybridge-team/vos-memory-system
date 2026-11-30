"""Exercise shared-storage snapshot isolation with synthetic tensors on the selected device."""
import argparse
import io
import json
from types import SimpleNamespace as NS

import torch

from handoff import extract_state, validate


def check(device):
    # Two work buckets sharing their first non-permanent counters, as observed in P2.
    ids = [11, 22]
    count, life = [torch.full((1, 2), fill, device=device) for fill in (0., 1e-7)]
    selection = torch.ones(1, 64, 2, device=device)
    work = NS(global_bucket_id=2, buckets={0: [11], 1: [22]}, perm_end_pt={0: 2, 1: 2},
              k={}, s={}, v={}, e={}, use_cnt={}, life_cnt={}, save_selection=True, save_usage=True)
    for index, obj in enumerate(ids):
        work.k[index] = torch.zeros(1, 64, 4, device=device)
        work.v[obj] = torch.zeros(1, 256, 4, device=device)
        work.s[index] = torch.ones(1, 1, 4, device=device)
        work.e[index] = selection
        work.use_cnt[index] = count
        work.life_cnt[index] = life
    long = NS(global_bucket_id=0, buckets={}, perm_end_pt={}, k={}, s={}, v={}, use_cnt={},
              life_cnt={}, save_selection=False, save_usage=True)
    memory = NS(work_mem=work, long_mem=long, use_long_term=True, count_long_term_usage=True,
                CK=64, CV=256, H=1, W=2, HW=2, config_stale=False, engaged=True,
                sensory={o: torch.zeros(1, 256, 1, 2, device=device) for o in ids},
                obj_v={o: torch.zeros(1, 16, 257, device=device) for o in ids})
    core = NS(memory=memory, network=NS(key_dim=64, value_dim=256, single_object=False),
              cfg=NS(model=NS(object_transformer=NS(num_queries=16, num_blocks=3))),
              flip_aug=False, stagger_ti={1, 2, 3, 4, 5}, curr_ti=5, last_mem_ti=5,
              last_mask=torch.zeros(1, 2, 16, 32, device=device),
              object_manager=NS(tmp_id_to_obj={i+1: NS(id=o, poke_count=0) for i, o in enumerate(ids)},
                                all_historical_object_ids=ids))
    snapshot = extract_state(core, mask_ids=ids, cursor=5)
    def decode():
        return torch.load(io.BytesIO(snapshot.data), weights_only=True, map_location=device)
    state = decode()
    validate(state)
    restored = state["work"]
    for field in ("use_cnt", "life_cnt", "e"):
        assert restored[field][0] is restored[field][1]
    restored["use_cnt"][0].add_(1)
    assert restored["use_cnt"][1].sum().item() == 2
    assert count.sum().item() == 0 and decode()["work"]["use_cnt"][0].sum().item() == 0
    state["mask_ids"].reverse()
    try:
        validate(state)
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted stale mask lineage")
    print(json.dumps(dict(device=device, torch=str(torch.__version__), bytes=len(snapshot.data),
                          shared_counters_and_selection=True, isolated_snapshot_and_source=True,
                          rejected_misaligned_ids=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    check(parser.parse_args().device)
