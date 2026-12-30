import torch
import torch.nn as nn
from typing import Any, Dict, List, Sequence, Union

from .lx_accelerator import LxAccelerator
from .lx_core import LxCore


_ENCODER_TYPES = ("trainable", "gaussian", "none")
_READOUT_PRESETS = ("full", "spread", "central", "inner_spread")


def resolve_readout_channels(
    readout_channels: Union[None, str, Sequence[int]],
    n_outputs: int,
    n_classes: int,
) -> List[int]:
    """
    Resolve a readout specification into a list of output-channel indices.

    - None or 'full'  : all n_outputs channels
    - 'spread'        : n_classes channels evenly spaced from 0 (step n_outputs // n_classes)
    - 'central'       : n_classes contiguous channels centred in the mesh
    - 'inner_spread'  : n_classes channels evenly spaced in [1, n_outputs - 2]
    - list of ints    : those channels, in that order
    """
    if readout_channels is None or (isinstance(readout_channels, str)
                                    and readout_channels == "full"):
        channels = list(range(n_outputs))
    elif isinstance(readout_channels, str):
        if n_classes > n_outputs:
            raise ValueError(
                f"Readout {readout_channels!r} needs n_classes ({n_classes}) "
                f"<= n_outputs ({n_outputs})")
        if readout_channels == "spread":
            step = n_outputs // n_classes
            channels = [i * step for i in range(n_classes)]
        elif readout_channels == "central":
            start = (n_outputs - n_classes) // 2
            channels = list(range(start, start + n_classes))
        elif readout_channels == "inner_spread":
            if n_classes == 1:
                channels = [n_outputs // 2]
            else:
                lo, hi = 1, n_outputs - 2
                channels = [round(lo + i * (hi - lo) / (n_classes - 1))
                            for i in range(n_classes)]
        else:
            raise ValueError(
                f"Unknown readout_channels {readout_channels!r}. "
                f"Expected one of {_READOUT_PRESETS}, None, or a list of indices.")
    else:
        channels = [int(c) for c in readout_channels]

    if len(channels) == 0:
        raise ValueError("readout_channels resolved to an empty list")
    bad = [c for c in channels if c < 0 or c >= n_outputs]
    if bad:
        raise ValueError(f"Readout channels {bad} out of range [0, {n_outputs - 1}]")
    if len(set(channels)) != len(channels):
        raise ValueError(f"Readout channels contain duplicates: {channels}")
    return channels


class LxHybridAccelerator(nn.Module, LxCore):
    """
    Hybrid electronic-photonic accelerator.

    Architecture
    ------------
    input [B, n_features]
      -> electronic encoder (optional)  : n_features -> n_inputs
      -> photonic core (LxAccelerator)  : n_inputs -> n_inputs (full output)
      -> readout                        : selected output channels
      -> electronic classifier (optional): n_readout -> n_classes

    Encoder (``encoder_type``), only built when n_features > n_inputs
    ------------------------------------------------------------------
    - 'trainable' : learned Linear(n_features -> n_inputs), output clamped to [0, 1]
    - 'gaussian'  : frozen random Gaussian projection (seeded by ``encoder_seed``,
                    never trained), output min-max normalised per sample to [0, 1]
    - 'none'      : no encoder; requires n_features <= n_inputs
    When n_features <= n_inputs the encoder is the identity for every type.

    Readout (``readout_channels``)
    ------------------------------
    None / 'full' (all channels), 'spread', 'central', 'inner_spread',
    or an explicit list of channel indices. See ``resolve_readout_channels``.

    Classifier (``use_classifier``)
    -------------------------------
    - True  : trainable Linear(n_readout -> n_classes) after the readout
    - False : the readout channels are the output (logits); requires
              n_readout == n_classes. Fully optical/ADC decision.

    Defaults (trainable encoder, full readout, classifier) keep the previous
    behaviour.
    """

    def __init__(
        self,
        n_features: int,
        n_inputs: int,
        n_classes: int,
        lx_module_list: Union[Dict[str, nn.Module], List[nn.Module]],
        encoder_type: str = "trainable",
        encoder_seed: int = 0,
        readout_channels: Union[None, str, Sequence[int]] = None,
        use_classifier: bool = True,
    ) -> None:
        super().__init__()

        if lx_module_list is None:
            raise ValueError("lx_module_list cannot be None")
        if encoder_type not in _ENCODER_TYPES:
            raise ValueError(
                f"Unknown encoder_type {encoder_type!r}. Expected one of {_ENCODER_TYPES}.")

        self.n_features   = n_features
        self.n_inputs     = n_inputs
        self.n_classes    = n_classes
        self.encoder_type = encoder_type
        self.use_classifier = bool(use_classifier)

        # -----------------------------------------------------------------
        # Electronic encoder
        # -----------------------------------------------------------------
        self._has_encoder = n_features > n_inputs

        if self._has_encoder:
            if encoder_type == "none":
                raise ValueError(
                    f"encoder_type='none' but n_features ({n_features}) > "
                    f"n_inputs ({n_inputs}): the input does not fit the mesh. "
                    "Use encoder_type='gaussian' (frozen) or 'trainable'.")
            if encoder_type == "gaussian":
                proj = nn.Linear(n_features, n_inputs, bias=False)
                rng = torch.Generator()
                rng.manual_seed(encoder_seed)
                nn.init.normal_(proj.weight, mean=0.0,
                                std=1.0 / n_inputs ** 0.5, generator=rng)
                proj.weight.requires_grad_(False)
                self._electronic_encoder = proj
            else:
                self._electronic_encoder = nn.Linear(n_features, n_inputs)
        else:
            self._electronic_encoder = nn.Identity()

        # -----------------------------------------------------------------
        # Photonic accelerator core (always full output; readout is done here)
        # -----------------------------------------------------------------
        self._ph_core = LxAccelerator(
            n_inputs=n_inputs,
            n_classes=n_inputs,
            lx_module_list=lx_module_list,
        )
        self._ph_core.set_full_output()

        # -----------------------------------------------------------------
        # Readout + electronic classifier
        # -----------------------------------------------------------------
        self._readout_spec = readout_channels
        channels = resolve_readout_channels(readout_channels, n_inputs, n_classes)

        if self.use_classifier:
            self._classifier = nn.Linear(len(channels), n_classes)
        else:
            self._classifier = None
        self._set_readout(channels)

    # ---------------------------------------------------------------------
    # LxCore hook
    # ---------------------------------------------------------------------
    @property
    def _core_model(self) -> nn.ModuleDict:
        """
        Return the underlying photonic core module container.
        """
        return self._ph_core._core_model

    # ---------------------------------------------------------------------
    # Readout control
    # ---------------------------------------------------------------------
    def _set_readout(self, channels: List[int]) -> None:
        n = len(channels)
        if self.use_classifier:
            if n != self._classifier.in_features:
                raise ValueError(
                    f"Readout has {n} channels but the classifier expects "
                    f"{self._classifier.in_features}. Build a new accelerator to "
                    "change the readout width when use_classifier=True.")
        elif n != self.n_classes:
            raise ValueError(
                f"use_classifier=False: the readout channels are the outputs, so "
                f"they must be n_classes ({self.n_classes}); got {n}: {channels}")
        self.readout_channels = list(channels)
        self.register_buffer(
            "_readout_index", torch.tensor(channels, dtype=torch.long),
            persistent=False)

    def set_readout_channels(
        self, readout_channels: Union[None, str, Sequence[int]]
    ) -> None:
        """Select which photonic outputs are read out (preset name or indices)."""
        channels = resolve_readout_channels(
            readout_channels, self.n_inputs, self.n_classes)
        self._set_readout(channels)
        self._readout_spec = readout_channels

    def set_central_slicing(self) -> None:
        """Read out n_classes contiguous central channels."""
        self.set_readout_channels("central")

    def set_full_output(self) -> None:
        """Read out all photonic output channels."""
        self.set_readout_channels(None)

    def set_custom_channels(self, channels: List[int]) -> None:
        """Read out the given photonic output channels."""
        self.set_readout_channels(list(channels))

    def set_max_pool(self) -> None:
        """Max-pool readout is not supported by the hybrid accelerator."""
        raise NotImplementedError(
            "LxHybridAccelerator does not support max-pool readout; use "
            "set_readout_channels(...) instead.")

    # ---------------------------------------------------------------------
    # Configuration helpers
    # ---------------------------------------------------------------------
    def get_current_config(self) -> Dict[str, Any]:
        """
        Return the current hybrid accelerator configuration.
        """
        return {
            "n_features": self.n_features,
            "n_inputs": self.n_inputs,
            "n_classes": self.n_classes,
            "has_encoder": self._has_encoder,
            "encoder_type": self.encoder_type,
            "encoder_trainable": self._has_encoder and self.encoder_type == "trainable",
            "readout_spec": self._readout_spec,
            "readout_channels": list(self.readout_channels),
            "use_classifier": self.use_classifier,
            "photonic_core": self._ph_core.get_current_config(),
        }

    # ---------------------------------------------------------------------
    # Metrics
    # ---------------------------------------------------------------------
    def get_metrics(self) -> Dict[str, Any]:
        """
        Return hybrid accelerator metrics.
        """
        return {
            "photonic_core": self._ph_core.get_metrics(),
            "electronic_encoder": {
                "type": self.encoder_type,
                "enabled": self._has_encoder,
            },
            "readout_channels": list(self.readout_channels),
            "classifier": None if self._classifier is None else {
                "type": self._classifier.__class__.__name__,
                "in_features": self._classifier.in_features,
                "out_features": self._classifier.out_features,
            },
        }

    # ---------------------------------------------------------------------
    # Forward path
    # ---------------------------------------------------------------------
    def forward(self, x_reals: torch.Tensor) -> torch.Tensor:
        """
        Execute the hybrid forward path.
        """
        x_reals = self._electronic_encoder(x_reals)
        if self.encoder_type == "gaussian" and self._has_encoder:
            x_min = x_reals.min(dim=1, keepdim=True).values
            x_max = x_reals.max(dim=1, keepdim=True).values
            x_reals = (x_reals - x_min) / (x_max - x_min + 1e-8)
        else:
            x_reals = torch.clamp(x_reals, 0.0, 1.0)
        y_reals = self._ph_core(x_reals)
        y_reals = y_reals.index_select(-1, self._readout_index)
        if self._classifier is not None:
            y_reals = self._classifier(y_reals)
        return y_reals
