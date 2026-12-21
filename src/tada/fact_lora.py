"""검색 학습용 선택 경로. 기본 모델은 고정하고 attention의 Q와 V만 조정한다."""

import json
import math
from pathlib import Path

RANK = 8
SCALE = 2.0
MAX_POSITIVES = 4


def attach(model):
    import torch
    from torch import nn
    from torch.nn.utils import parametrize

    class Update(nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.down = nn.Parameter(weight.new_empty(RANK, weight.shape[1]))
            self.up = nn.Parameter(weight.new_zeros(weight.shape[0], RANK))
            nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

        def forward(self, weight):
            return weight + (self.up @ self.down) * SCALE

    model.requires_grad_(False)
    layers = {}
    for name, module in list(model.named_modules()):
        if isinstance(module, torch.nn.Linear) and name.rsplit(".", 1)[-1] in {
            "query",
            "value",
            "q_proj",
            "v_proj",
        }:
            parametrize.register_parametrization(module, "weight", Update(module.weight))
            layers[name] = module
    if not layers:
        raise ValueError(
            "이 기반 모델의 어텐션은 LoRA를 지원하지 않습니다. 기본 학습 방식을 선택하세요."
        )
    return layers


def save(model, target: Path, layers, base: str):
    """학습을 계속할 수 있도록 원본 파라미터는 유지하고 배포 파일에만 합친다."""
    import torch
    from safetensors.torch import save_file

    state = {
        k: v.detach().half()
        for k, v in model.state_dict().items()
        if ".parametrizations.weight." not in k
    }
    adapter = {}
    with torch.no_grad():
        for name, layer in layers.items():
            state[name + ".weight"] = layer.weight.half()
            update = layer.parametrizations.weight[0]
            for key in ("down", "up"):
                adapter[name + "." + key] = getattr(update, key).detach().cpu().contiguous()
    model.save_pretrained(target, state_dict=state)
    save_file(adapter, str(target / "fact_lora.safetensors"))
    (target / "fact_lora.json").write_text(
        json.dumps(
            {
                "method": "fact_lora_v1",
                "rank": RANK,
                "scale": SCALE,
                "base": base,
                "layers": list(layers),
            }
        ),
        encoding="utf-8",
    )


def restore(model, folder: Path):
    """기반 모델에 저장한 어댑터를 다시 연결한다."""
    import torch
    from safetensors.torch import load_file

    meta = json.loads((folder / "fact_lora.json").read_text(encoding="utf-8"))
    if (meta["method"], meta["rank"], meta["scale"]) != ("fact_lora_v1", RANK, SCALE):
        raise ValueError("LoRA 형식이 일치하지 않습니다.")
    layers = attach(model)
    if list(layers) != meta["layers"]:
        raise ValueError("기반 모델의 구조가 일치하지 않습니다.")
    state = load_file(str(folder / "fact_lora.safetensors"))
    with torch.no_grad():
        for name, layer in layers.items():
            update = layer.parametrizations.weight[0]
            for key in ("down", "up"):
                getattr(update, key).copy_(state[name + "." + key])
    return layers


def loss(scores, passages, targets, excluded):
    """정답 등급에 따라 목표 확률을 나누고 다른 행의 중복·관련 문서는 분모에서 뺀다."""
    import torch

    weights = torch.tensor(
        [[row.get(doc, 0) for doc in passages] for row in targets],
        device=scores.device,
        dtype=torch.float32,
    )
    blocked = torch.tensor(
        [[doc in skip for doc in passages] for skip in excluded],
        device=scores.device,
        dtype=torch.bool,
    )
    probabilities = weights / weights.sum(dim=1, keepdim=True)
    logits = scores.float().masked_fill(blocked & (weights == 0), torch.finfo(torch.float32).min)
    return torch.nn.functional.cross_entropy(logits, probabilities)
