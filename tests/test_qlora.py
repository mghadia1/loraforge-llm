from __future__ import annotations

import json
import sys
from dataclasses import replace
from random import Random
from types import SimpleNamespace

import pytest

from loraforge.config import default_config
from loraforge.provenance import EvidenceError
from loraforge.qlora import attach_lora, parameter_report, verify_saved_adapter_config


class Parameter:
    def __init__(self, size: int, requires_grad: bool):
        self.size = size
        self.requires_grad = requires_grad

    def numel(self):
        return self.size


class Model:
    def __init__(self, values):
        self.values = values

    def parameters(self):
        return [parameter for _, parameter in self.values]

    def named_parameters(self):
        return self.values


def test_adapter_initialization_uses_the_configured_seed(monkeypatch) -> None:
    config = default_config()
    rng = Random()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(manual_seed=rng.seed))
    monkeypatch.setitem(
        sys.modules,
        "peft",
        SimpleNamespace(
            LoraConfig=lambda **kwargs: kwargs,
            prepare_model_for_kbit_training=lambda model, **kwargs: model,
            get_peft_model=lambda model, peft_config: rng.random(),
        ),
    )

    rng.seed(1)
    first = attach_lora(object(), config)
    rng.seed(2)
    second = attach_lora(object(), config)
    other_config = replace(config, data=replace(config.data, seed=config.data.seed + 1))

    assert first == second == Random(config.data.seed).random()
    assert attach_lora(object(), other_config) == Random(other_config.data.seed).random()


def test_parameter_report_requires_only_lora_trainable() -> None:
    model = Model(
        [
            ("base.weight", Parameter(10_000, False)),
            ("layer.lora_A.weight", Parameter(100, True)),
            ("layer.lora_B.weight", Parameter(100, True)),
        ]
    )
    report = parameter_report(model)
    assert report["trainable_parameters"] == 200
    assert report["trainable_percent"] == pytest.approx(200 / 10_200 * 100)


class Params4bit(Parameter):
    """Stands in for the bitsandbytes tensor that packs two weights per byte."""

    def element_size(self):
        return 1


def test_four_bit_weights_are_unpacked_before_the_percentage_is_computed() -> None:
    model = Model(
        [
            ("base.weight", Params4bit(3_500_000_000, False)),
            ("layer.lora_A.weight", Parameter(20_000_000, True)),
            ("layer.lora_B.weight", Parameter(20_000_000, True)),
        ]
    )
    report = parameter_report(model)
    # 3.5e9 stored bytes hold 7e9 real parameters, so the denominator doubles
    assert report["total_parameters"] == 7_040_000_000
    assert report["stored_tensor_elements"] == 3_540_000_000
    assert report["trainable_percent"] == pytest.approx(100 * 40_000_000 / 7_040_000_000)
    # counting the packed tensor raw would have inflated this to ~1.13%
    assert report["trainable_percent"] < 0.6


def test_parameter_report_rejects_accidentally_trainable_base_weight() -> None:
    model = Model(
        [
            ("base.weight", Parameter(10_000, True)),
            ("layer.lora_A.weight", Parameter(100, True)),
        ]
    )
    with pytest.raises(ValueError, match="non-adapter"):
        parameter_report(model)


def write_saved_config(path, **updates) -> None:
    config = default_config()
    payload = {
        "base_model_name_or_path": config.model_name,
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": config.lora.rank,
        "lora_alpha": config.lora.alpha,
        "lora_dropout": config.lora.dropout,
        "bias": config.lora.bias,
        "target_modules": list(reversed(config.lora.target_modules)),
        "rank_pattern": {},
        "alpha_pattern": {},
        "revision": None,
    }
    payload.update(updates)
    path.mkdir()
    (path / "adapter_config.json").write_text(json.dumps(payload), encoding="utf-8")


def test_saved_adapter_config_matches_the_frozen_protocol(tmp_path) -> None:
    adapter = tmp_path / "adapter"
    write_saved_config(adapter)

    verified = verify_saved_adapter_config(adapter, default_config())

    assert verified["r"] == 16


def test_saved_adapter_config_rejects_duplicate_protocol_fields(tmp_path) -> None:
    adapter = tmp_path / "adapter"
    write_saved_config(adapter)
    path = adapter / "adapter_config.json"
    path.write_text(
        path.read_text(encoding="utf-8").replace('"r": 16', '"r": 4, "r": 16'),
        encoding="utf-8",
    )

    with pytest.raises(EvidenceError, match="duplicate JSON object key 'r'"):
        verify_saved_adapter_config(adapter, default_config())


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"base_model_name_or_path": "unrelated/model"}, "base_model_name_or_path"),
        ({"r": 4}, "saved adapter r"),
        ({"lora_alpha": 16}, "lora_alpha"),
        ({"lora_dropout": 0.0}, "lora_dropout"),
        ({"target_modules": ["q_proj"]}, "target_modules"),
        ({"rank_pattern": {"q_proj": 4}}, "rank_pattern"),
        ({"fan_in_fan_out": True}, "fan_in_fan_out"),
        ({"alora_invocation_tokens": [11]}, "alora_invocation_tokens"),
        ({"arrow_config": {"top_k": 1}}, "arrow_config"),
        ({"use_bdlora": {"block_size": 4}}, "use_bdlora"),
        ({"ensure_weight_tying": True}, "ensure_weight_tying"),
        ({"init_lora_weights": "olora"}, "init_lora_weights"),
        ({"astra_config": {"enabled": True}}, "astra_config"),
        ({"corda_config": {"enabled": True}}, "corda_config"),
        ({"eva_config": {"rho": 2.0}}, "eva_config"),
        ({"loftq_config": {"loftq_bits": 4}}, "loftq_config"),
        ({"lora_ga_config": {"enabled": True}}, "lora_ga_config"),
        ({"megatron_config": {"enabled": True}}, "megatron_config"),
        ({"velora_config": {"num_groups": 64}}, "velora_config"),
        ({"monteclora_config": {"num_samples": 8}}, "monteclora_config"),
        ({"kasa_config": {"enabled": True}}, "kasa_config"),
        ({"use_dora": True}, "use_dora"),
        ({"use_dora": 0}, "use_dora"),
        ({"revision": "0" * 40}, "revision"),
    ],
)
def test_saved_adapter_config_rejects_protocol_drift(tmp_path, updates, message) -> None:
    adapter = tmp_path / "adapter"
    write_saved_config(adapter, **updates)

    with pytest.raises(EvidenceError, match=message):
        verify_saved_adapter_config(adapter, default_config())
