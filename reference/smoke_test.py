import torch
from src.narrow import STGCN, Dyn
from src.wide import Wide
from src.federation import public_state, weighted_average, local_epoch

torch.set_num_threads(1)
torch.manual_seed(73)
x = torch.randn(3, 4, 24)
graph = -torch.eye(4)
for fedavg, static, dynamic, width in [(STGCN(), STGCN(True), Dyn(), 26636),
                                        (Wide(), Wide("specres"), Wide("dynspec"), 191852)]:
    base = public_state(fedavg.state_dict())
    assert sum(p.numel() for p in base.values()) == width
    static.load_state_dict(base, strict=False)
    dynamic.load_state_dict(static.state_dict(), strict=False)
    for model in (fedavg, static, dynamic): model.eval()
    with torch.no_grad():
        a = fedavg(x[..., :12].unsqueeze(1), graph)
        b = dynamic(x[..., :12].unsqueeze(1), graph)
        assert a.shape == (3, 4, 12) and torch.equal(a, b)
    optimizer = torch.optim.Adam(dynamic.parameters(), lr=.003, weight_decay=.0001)
    local_epoch(dynamic, optimizer, x, graph, 73, 0, 0, 0, 2)
    owned = {k: p.clone() for k, p in dynamic.state_dict().items() if k not in base}
    dynamic.load_state_dict(weighted_average([base, base], [1, 1]), strict=False)
    assert all(torch.equal(dynamic.state_dict()[k], v) for k, v in owned.items())
assert sum(v.numel() for k, v in Wide().state_dict().items() if k.startswith("norms.")) == 352
print("FedST-DynSpecRes smoke test passed")
