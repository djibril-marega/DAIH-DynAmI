from types import SimpleNamespace

import pytest

from daih.offline_training.offline import OfflineConfig, OfflineTrainer


def make_trainer(config=None):
    return OfflineTrainer(SimpleNamespace(), config=config)


def test_top_k_override_pins_manual_value_at_initialization():
    trainer = make_trainer({"initial_top_k": 1, "top_k_override": 20})
    assert trainer.top_k == 20
    assert trainer.config.top_k_override == 20


def test_none_keeps_default_initial_top_k_and_adaptive_mode():
    trainer = make_trainer({"initial_top_k": 4, "top_k_override": None})
    assert trainer.top_k == 4
    assert trainer.config.top_k_override is None


def test_manual_override_wins_over_checkpoint_top_k():
    saved = make_trainer({"initial_top_k": 1})
    state = saved.state_dict()
    state["macro_controller"]["top_k"] = 3

    resumed = make_trainer({"initial_top_k": 1, "top_k_override": 20})
    resumed.load_state_dict(state)

    assert resumed.top_k == 20
    assert resumed.config.top_k_override == 20


def test_no_override_restores_checkpoint_top_k_and_adaptive_mode():
    saved = make_trainer({"initial_top_k": 1})
    state = saved.state_dict()
    state["macro_controller"]["top_k"] = 7

    resumed = make_trainer({"initial_top_k": 1, "top_k_override": None})
    resumed.load_state_dict(state)

    assert resumed.top_k == 7
    assert resumed.config.top_k_override is None


def test_top_k_override_must_be_positive():
    with pytest.raises(ValueError, match="top_k_override"):
        make_trainer({"top_k_override": 0})
