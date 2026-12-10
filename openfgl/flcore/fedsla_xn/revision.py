"""Model snapshot and weighted aggregation helpers from OpenFGL."""
import torch


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def average_shared(states, weights):
    if not states or len(states) != len(weights) or sum(weights) <= 0:
        raise ValueError("invalid aggregation inputs")
    if any(tuple(state) != tuple(states[0]) for state in states):
        raise ValueError("shared keys differ")
    normalized = torch.tensor(weights, dtype=torch.float64)
    normalized = normalized / normalized.sum()
    result = {}
    for name, reference in states[0].items():
        accumulator = torch.zeros_like(reference, dtype=torch.float64)
        for weight, state in zip(normalized.tolist(), states):
            accumulator.add_(state[name].to(torch.float64), alpha=weight)
        result[name] = accumulator.to(reference.dtype)
    return result
