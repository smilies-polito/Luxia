"""LxHybridAccelerator: optional encoder, selectable readout, optional classifier."""
from collections import OrderedDict

import pytest
import torch
import torch.nn as nn

from luxia import LxHybridAccelerator
from luxia.lx_hybrid_accelerator import resolve_readout_channels

N_IN = 64
N_CLS = 10


class _Scale(nn.Module):
    """Stand-in photonic core: output channel i = (i + 1) * mean(input)."""

    def forward(self, x):
        idx = torch.arange(1, x.shape[-1] + 1, dtype=x.dtype)
        return x.mean(dim=-1, keepdim=True) * idx


def _make(n_features=N_IN, **kw):
    return LxHybridAccelerator(
        n_features=n_features, n_inputs=N_IN, n_classes=N_CLS,
        lx_module_list=OrderedDict(core=_Scale()), **kw)


def _trainable_names(m):
    return {n for n, p in m.named_parameters() if p.requires_grad}


# --- readout resolution ------------------------------------------------------

def test_resolve_presets():
    assert resolve_readout_channels("spread", 64, 10) == [0, 6, 12, 18, 24, 30, 36, 42, 48, 54]
    assert resolve_readout_channels("central", 64, 10) == list(range(27, 37))
    inner = resolve_readout_channels("inner_spread", 64, 10)
    assert inner[0] == 1 and inner[-1] == 62 and len(inner) == 10
    assert resolve_readout_channels(None, 64, 10) == list(range(64))
    assert resolve_readout_channels("full", 64, 10) == list(range(64))
    assert resolve_readout_channels([5, 1, 9], 64, 3) == [5, 1, 9]


@pytest.mark.parametrize("bad", ["nope", [64], [-1], [1, 1], []])
def test_resolve_rejects_invalid(bad):
    with pytest.raises(ValueError):
        resolve_readout_channels(bad, 64, 10)


# --- defaults keep the previous behaviour -------------------------------------

def test_default_is_full_readout_with_classifier():
    m = _make()
    assert m.use_classifier and m.readout_channels == list(range(N_IN))
    assert m._classifier.in_features == N_IN
    assert m(torch.rand(3, N_IN)).shape == (3, N_CLS)


# --- no classifier: readout channels are the outputs --------------------------

def test_no_classifier_returns_selected_channels():
    m = _make(readout_channels="spread", use_classifier=False)
    x = torch.rand(4, N_IN)
    y = m(x)
    full = _Scale()(x)
    assert y.shape == (4, N_CLS)
    assert torch.allclose(y, full[:, [0, 6, 12, 18, 24, 30, 36, 42, 48, 54]])
    assert not any(n.startswith("_classifier") for n in _trainable_names(m))
    assert m.get_metrics()["classifier"] is None


def test_no_classifier_requires_n_classes_channels():
    with pytest.raises(ValueError):
        _make(readout_channels=None, use_classifier=False)       # 64 != 10
    with pytest.raises(ValueError):
        _make(readout_channels=[0, 1, 2], use_classifier=False)  # 3 != 10


def test_classifier_on_selected_channels():
    m = _make(readout_channels="spread", use_classifier=True)
    assert m._classifier.in_features == N_CLS
    assert m(torch.rand(2, N_IN)).shape == (2, N_CLS)


def test_set_custom_channels_changes_readout():
    m = _make(readout_channels="spread", use_classifier=False)
    chans = list(range(10, 20))
    m.set_custom_channels(chans)
    x = torch.rand(2, N_IN)
    assert torch.allclose(m(x), _Scale()(x)[:, chans])
    m.set_central_slicing()
    assert m.readout_channels == list(range(27, 37))
    with pytest.raises(ValueError):
        m.set_full_output()          # 64 channels, no classifier
    with pytest.raises(NotImplementedError):
        m.set_max_pool()


def test_classifier_readout_width_is_fixed():
    m = _make(readout_channels="spread", use_classifier=True)
    with pytest.raises(ValueError):
        m.set_full_output()          # classifier expects 10 inputs


# --- encoder ----------------------------------------------------------------

def test_gaussian_encoder_is_frozen_and_seeded():
    a = _make(n_features=784, encoder_type="gaussian", encoder_seed=42,
              readout_channels="spread", use_classifier=False)
    b = _make(n_features=784, encoder_type="gaussian", encoder_seed=42,
              readout_channels="spread", use_classifier=False)
    assert not a._electronic_encoder.weight.requires_grad
    assert torch.equal(a._electronic_encoder.weight, b._electronic_encoder.weight)
    assert _trainable_names(a) == set()      # nothing electronic is trained
    y = a(torch.rand(2, 784))
    assert y.shape == (2, N_CLS)


def test_trainable_encoder_is_trained():
    m = _make(n_features=784, encoder_type="trainable",
              readout_channels="spread", use_classifier=False)
    assert "_electronic_encoder.weight" in _trainable_names(m)


def test_encoder_none():
    m = _make(encoder_type="none", readout_channels="spread", use_classifier=False)
    assert isinstance(m._electronic_encoder, nn.Identity)
    with pytest.raises(ValueError):
        _make(n_features=784, encoder_type="none")
    with pytest.raises(ValueError):
        _make(encoder_type="bogus")


def test_readout_follows_device_buffer_not_in_state_dict():
    m = _make(readout_channels="spread", use_classifier=False)
    assert "_readout_index" not in m.state_dict()
