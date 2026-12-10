import torch
from torch.nn import functional as F


def public_state(state, fedbn=False):
    private = ("res_u.", "res_v.", "gates.") + (("norms.",) if fedbn else ())
    return {name: value.detach().cpu().clone() for name, value in state.items() if not name.startswith(private)}


def weighted_average(states, sizes):
    total = sum(sizes)
    if total <= 0 or len(states) != len(sizes):
        raise ValueError("Pair every client state with a positive total TRAIN weight")
    return {key: sum(state[key] * (count / total) for state, count in zip(states, sizes)) for key in states[0]}


def local_epoch(model, optimizer, windows, graph, seed, round_index, client_id, epoch_index, microbatch):
    generator = torch.Generator(device=windows.device)
    generator.manual_seed(seed * 1000000 + 19 + round_index * 100003 + client_id * 1009 + epoch_index * 5000003)
    order = torch.randperm(len(windows), device=windows.device, generator=generator)
    model.train()
    for logical in order.split(1024):
        optimizer.zero_grad(set_to_none=True)
        for part in logical.split(microbatch):
            batch = windows[part]
            with torch.autocast(windows.device.type, dtype=torch.bfloat16, enabled=windows.is_cuda):
                prediction = model(batch[..., :12].unsqueeze(1), graph)
            loss = F.l1_loss(prediction.float(), batch[..., 12:])
            loss += .0005 * sum(param.square().sum() for param in model.residuals())
            if hasattr(model, "gates"):
                loss += .0005 * sum(param.square().sum() for param in model.gates.parameters())
            (loss * (len(part) / len(logical))).backward()
        optimizer.step()
