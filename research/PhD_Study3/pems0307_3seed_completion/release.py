import ast
import re
import subprocess
import sys
import zipfile
import io_utils as io


def extract(path,name):
    source=path.read_text(encoding='utf8')
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name==name)
    return ast.get_source_segment(source,node)+'\n'


def build():
    narrow=extract(io.BASE/'fedst_traffic_v1/run.py','STGCN')
    dyn=extract(io.BASE/'fedst_traffic_v3/run.py','Dyn').replace('Dyn(v.STGCN)','Dyn(STGCN)')
    wide=extract(io.BASE/'fedst_traffic_v8_wide_backbone/model.py','Wide')
    files={
        'README.md':'''# FedST-DynSpecRes reference implementation

The package provides the two-block Chebyshev STGCN with static and traffic-conditioned rank-2 spatial residuals, plus the wide LayerNorm variant. Optimizer state and each client's spectral residuals and gates remain local. `public_state` and `weighted_average` implement sample-weighted sharing.

Run `python -B smoke_test.py` using an environment with PyTorch. The smoke test works offline with synthetic tensors. Inputs are `[batch, 1, sensors, 12]`; provide the fixed negative symmetrically normalized adjacency for each local graph. Predictions are `[batch, sensors, 12]`. Use chronological TRAIN-only normalization and preserve 24-step window boundaries. The three-day Cycle policy uses the static residual for history shorter than 2,016 steps. Wide FedBN keeps channel LayerNorm affine parameters private.

For the replication use persistent Adam (learning rate 0.003, weight decay 0.0001), L1, 50 rounds, two local epochs and logical batch 1,024. The wide backbone uses microbatch 128. Keep the private regularization and paired shuffle in `src/federation.py`. Freeze checkpoints using equal-client DEV MAE. Preserve historical selection rules when quoting frozen historical results.
''',
        'requirements.txt':'torch>=2.1\n',
        'src/__init__.py':'"""FedST model and federation."""\n',
        'src/narrow.py':'import torch\nfrom torch import nn\nfrom torch.nn import functional as F\nH=32\n'+narrow+'\n'+dyn,
        'src/wide.py':'import torch\nfrom torch import nn\nfrom torch.nn import functional as F\nH=88\n'+wide,
        'src/federation.py':'''import torch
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
''',
        'smoke_test.py':'''import torch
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
''',
    }
    folder=io.HERE/'release_code';folder.mkdir(exist_ok=True)
    for name,text in files.items():
        assert not re.search(r'/(?:home|Users)/|[A-Z]:\\Users\\|[\w.+-]+@[\w.-]+\.[a-z]{2,}',text,re.I)
        if name.endswith('.py'):compile(text,name,'exec')
        io.target(folder/name).write_text(text,encoding='utf8')
    run=subprocess.run([sys.executable,'-B','smoke_test.py'],cwd=folder,text=True,capture_output=True)
    io.target('release_smoke.log').write_text(run.stdout+run.stderr,encoding='utf8');assert run.returncode==0,run.stdout+run.stderr
    bundle=io.target('FedST-DynSpecRes-Release.zip');tmp=io.temporary(bundle)
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for name in sorted(files):z.write(folder/name,name)
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(bundle)
    return dict(smoke_exit_code=0,anonymity_scan_passed=True,sha256=io.sha(bundle))
