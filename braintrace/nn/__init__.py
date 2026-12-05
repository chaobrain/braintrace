# Copyright 2024 BrainX Ecosystem Limited. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Neural-network layers wired for Eligibility Trace Propagation (ETP).

This subpackage mirrors a subset of :mod:`brainstate.nn` but routes the
trainable forward passes through ETP primitives (``braintrace.matmul``,
``braintrace.conv``, ``braintrace.sparse_matmul``, ``braintrace.lora_matmul``,
``braintrace.element_wise``). As a result, the parameters of these layers are
automatically recognised by the ETP compiler and become eligible for online
learning, while the public construction and call signatures stay compatible
with their :mod:`brainstate.nn` counterparts.

The exported building blocks fall into four groups:

- **Linear maps** — :class:`Linear`, :class:`GroupedLinear`, :class:`SignedWLinear`,
  :class:`ScaledWSLinear`, :class:`SparseLinear`, :class:`LoRA`.
- **Embeddings** — :class:`Embedding`.
- **Convolutions** — :class:`Conv1d`, :class:`Conv2d`, :class:`Conv3d`.
- **Read-outs** — :class:`LeakyRateReadout`.
- **Recurrent cells** — :class:`ValinaRNNCell`, :class:`GRUCell`,
  :class:`MGUCell`, :class:`LSTMCell`, :class:`URLSTMCell`,
  :class:`MinimalRNNCell`, :class:`MiniGRU`, :class:`MiniLSTM`,
  :class:`LRUCell`, :class:`CFNCell`.

Activation, normalisation and pooling layers are intentionally not
re-implemented here; accessing them through ``braintrace.nn`` emits a
:class:`DeprecationWarning` and forwards to :mod:`brainstate.nn` /
:mod:`brainpy.state`. The :mod:`brainpy.state` forwards need the optional
``brainpy`` extra (``pip install "braintrace[brainpy]"``).
"""

from __future__ import annotations

from typing import Any

from ._conv import Conv1d, Conv2d, Conv3d
from ._embedding import Embedding
from ._linear import Linear, GroupedLinear, SignedWLinear, ScaledWSLinear, SparseLinear, LoRA
from ._readout import LeakyRateReadout
from ._rnn import (
    ValinaRNNCell, GRUCell, MGUCell, LSTMCell, URLSTMCell, MinimalRNNCell,
    MiniGRU, MiniLSTM, LRUCell, CFNCell,
)

__all__ = [
    # conv
    'Conv1d', 'Conv2d', 'Conv3d',
    # linear
    'Linear', 'GroupedLinear', 'SignedWLinear', 'ScaledWSLinear', 'SparseLinear', 'LoRA',
    # embedding
    'Embedding',
    # readout
    'LeakyRateReadout',
    # rnn
    'ValinaRNNCell', 'GRUCell', 'MGUCell', 'LSTMCell', 'URLSTMCell',
    'MinimalRNNCell', 'MiniGRU', 'MiniLSTM', 'LRUCell', 'CFNCell',
]

# Names that ``__getattr__`` forwards, with a DeprecationWarning, to the
# package that now owns them. Kept as module-level constants (rather than
# literals inside ``__getattr__``) so ``__dir__`` can advertise them: without
# that, none of these ~50 names is tab-completable even though every one of
# them still resolves. Mirrors ``braintrace/__init__.py``.
_DEPRECATED_TO_BRAINPY_STATE = (
    'IF', 'LIF', 'ALIF', 'Expon', 'Alpha', 'DualExpon', 'STP', 'STD',
)

_DEPRECATED_TO_BRAINSTATE_NN = (
    'ReLU', 'RReLU', 'Hardtanh', 'ReLU6', 'Sigmoid', 'Hardsigmoid',
    'Tanh', 'SiLU', 'Mish', 'Hardswish', 'ELU', 'CELU', 'SELU', 'GLU', 'GELU',
    'Hardshrink', 'LeakyReLU', 'LogSigmoid', 'Softplus', 'Softshrink', 'PReLU',
    'Softsign', 'Tanhshrink', 'Softmin', 'Softmax', 'Softmax2d', 'LogSoftmax',
    'Dropout', 'Dropout1d', 'Dropout2d', 'Dropout3d',
    'Identity', 'SpikeBitwise',

    'Flatten', 'Unflatten',
    'AvgPool1d', 'AvgPool2d', 'AvgPool3d',
    'MaxPool1d', 'MaxPool2d', 'MaxPool3d',
    'AdaptiveAvgPool1d', 'AdaptiveAvgPool2d', 'AdaptiveAvgPool3d',
    'AdaptiveMaxPool1d', 'AdaptiveMaxPool2d', 'AdaptiveMaxPool3d',

    'BatchNorm0d', 'BatchNorm1d', 'BatchNorm2d', 'BatchNorm3d',
    'LayerNorm', 'RMSNorm', 'GroupNorm',
)


def __getattr__(name: str) -> Any:
    import warnings
    if name in _DEPRECATED_TO_BRAINPY_STATE:
        warnings.warn(
            f'braintrace.nn.{name} is deprecated. Use brainpy.state.{name} instead.',
            DeprecationWarning,
            stacklevel=2
        )
        try:
            import brainpy.state
        except ImportError as e:
            raise ImportError(
                f'braintrace.nn.{name} forwards to brainpy.state.{name}, and brainpy.state '
                f'could not be imported. brainpy is an optional dependency of braintrace; '
                f'install it with: pip install "braintrace[brainpy]"'
            ) from e
        return getattr(brainpy.state, name)

    if name in _DEPRECATED_TO_BRAINSTATE_NN:
        warnings.warn(
            f'braintrace.nn.{name} is deprecated. Use brainstate.nn.{name} instead.',
            DeprecationWarning,
            stacklevel=2
        )
        import brainstate
        return getattr(brainstate.nn, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(
        list(__all__)
        + list(_DEPRECATED_TO_BRAINPY_STATE)
        + list(_DEPRECATED_TO_BRAINSTATE_NN)
    )
