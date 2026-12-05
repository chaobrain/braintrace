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
#
# Author: Chaoming Wang <chaobrain@foxmail.com>
# Date: 2024-04-03
# Copyright: 2024, Chaoming Wang
# ==============================================================================

# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import Dict, Any, Optional, Tuple, cast

import brainstate

from braintrace._compiler import ETraceGraph, CompilationReport
from .graph_executor import ETraceGraphExecutor
from .sequence import SequenceDriverMixin
from .._typing import Path

__all__ = [
    'ETraceAlgorithm',
    'EligibilityTrace',
]


class EligibilityTrace(brainstate.ShortTermState):
    """Store the eligibility trace carried by an online-learning algorithm.

    Parameters
    ----------
    value : PyTree[ArrayLike]
        The initial eligibility-trace value.
    name : str, optional
        The state name.
    **metadata : Any
        Additional metadata stored with the state.

    Examples
    --------
    An eligibility trace wraps an array-valued state, just like any other
    :class:`brainstate.ShortTermState`:

    .. code-block:: python

        >>> import jax.numpy as jnp
        >>> import braintrace
        >>>
        >>> trace = braintrace.EligibilityTrace(jnp.zeros((3, 4)))
        >>> trace.value.shape
        (3, 4)

    """
    __module__ = 'braintrace'


def descended_scan_length(graph: ETraceGraph) -> Optional[int]:
    """The length of the longest scan that *graph* descends, or ``None``.

    A descended scan holds an ETP relation or a hidden group in its body; a
    group can be descended without any relation (all body weights used
    through plain ops), so both are read. Unrolling the scan, with
    ``ControlFlowPolicy(scan_unroll_limit=length)``, removes the descent.
    """
    lengths = [r.control_flow_context.scan.length
               for r in graph.hidden_param_op_relations
               if r.control_flow_context is not None]
    lengths += [g.descent.scan.length for g in graph.hidden_groups if g.descent is not None]
    return max(lengths) if lengths else None


#: The algorithms the scan-descent refusal names: they run a descended scan
#: with their default configuration (``scan_descent_hint_test`` checks it).
DESCENT_ALGORITHMS: Tuple[str, ...] = ('D_RTRL', 'EProp')


class ETraceAlgorithm(SequenceDriverMixin, brainstate.nn.Module):
    r"""Provide the base interface for eligibility-trace algorithms.

    Parameters
    ----------
    model : brainstate.nn.Module
        The model function, which receives the input arguments and returns the model output.
    graph_executor : ETraceGraphExecutor
        The executor used to evaluate the compiled eligibility-trace graph.
    name : str, optional
        The name of the etrace algorithm.

    Attributes
    ----------
    graph : ETraceGraph
        The compiled eligibility-trace graph.
    executor : ETraceGraphExecutor
        The executor associated with ``graph``.
    report : CompilationReport
        Structured diagnostics produced by graph compilation.
    param_states : Dict[Hashable, brainstate.ParamState]
        The weight states.
    hidden_states : Dict[Hashable, brainstate.HiddenState]
        The hidden states.
    other_states : Dict[Hashable, brainstate.State]
        The other states.
    is_compiled : bool
        Whether the etrace algorithm has been compiled.
    running_index : brainstate.LongTermState[int]
        Zero-based count of previously-completed ``update()`` calls: it reads
        ``0`` during the first call, ``1`` during the second, and so on --
        i.e. the value used *inside* a given ``update()`` is the
        pre-increment count, not the 1-based call number. It is incremented
        by one immediately after each ``update()`` completes, and reset back
        to ``0`` by ``reset_state()``.
    """
    __module__ = 'braintrace'

    def __init__(
        self,
        model: brainstate.nn.Module,
        graph_executor: ETraceGraphExecutor,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(name=name)  # type: ignore[call-arg]  # brainstate hides Module.__init__ from type checkers

        # the model
        if not isinstance(model, brainstate.nn.Module):
            raise ValueError(
                f'The model should be a brainstate.nn.Module, this can help us to '
                f'better obtain the program structure. But we got {type(model)}.'
            )
        self.model4compile = model

        # the graph
        if not isinstance(graph_executor, ETraceGraphExecutor):
            raise ValueError(
                f'The graph should be a ETraceGraphExecutor, this can help us to '
                f'better obtain the program structure. But we got {type(graph_executor)}.'
            )
        self.graph_executor = graph_executor

        # The flag to indicate whether the etrace algorithm has been compiled
        self.is_compiled = False

        # the running index
        self.running_index = brainstate.LongTermState(0)

        # other states
        self._param_states: Optional[brainstate.util.FlattedDict] = None
        self._hidden_states: Optional[brainstate.util.FlattedDict] = None
        self._other_states: Optional[brainstate.util.FlattedDict] = None

    @property
    def graph(self) -> ETraceGraph:
        """
        Get the etrace graph.

        Returns
        -------
        ETraceGraph
            The etrace graph.
        """
        return self.graph_executor.graph

    @property
    def report(self) -> CompilationReport:
        """Structured, read-only report of the compiled eligibility-trace graph.

        Returns
        -------
        CompilationReport
            A view over :attr:`graph`.

        Raises
        ------
        RuntimeError
            If accessed before the graph has been compiled.
        """
        if not self.is_compiled:
            raise RuntimeError(
                'The eligibility-trace graph is not compiled yet. Build the '
                'learner with braintrace.compile(...) (or call .compile_graph(...)) '
                'before accessing .report.'
            )
        return CompilationReport(self.graph)

    @property
    def executor(self) -> ETraceGraphExecutor:
        """
        Get the etrace graph executor.

        Returns
        -------
        ETraceGraphExecutor
            The etrace graph executor.
        """
        return self.graph_executor

    @property
    def param_states(self) -> brainstate.util.FlattedDict:
        """
        Get the parameter weight states.

        Returns
        -------
        brainstate.util.FlattedDict[Path, brainstate.ParamState]
            The parameter weight states.
        """
        if self._param_states is None:
            self._split_state()
        assert self._param_states is not None
        return self._param_states

    @property
    def hidden_states(self) -> brainstate.util.FlattedDict:
        """
        Get the hidden states.

        Returns
        -------
        brainstate.util.FlattedDict[Path, brainstate.HiddenState]
            The hidden states.
        """
        if self._hidden_states is None:
            self._split_state()
        assert self._hidden_states is not None
        return self._hidden_states

    @property
    def other_states(self) -> brainstate.util.FlattedDict:
        """
        Get the other states.

        Returns
        -------
        brainstate.util.FlattedDict[Path, brainstate.State]
            The other states.
        """
        if self._other_states is None:
            self._split_state()
        assert self._other_states is not None
        return self._other_states

    @property
    def _seq_param_states(self) -> brainstate.util.FlattedDict:
        """Sequence-driver hook: the default set of weights to differentiate."""
        return self.param_states

    @property
    def _seq_vjp_method(self) -> Optional[str]:
        """Sequence-driver hook: this learner's ``vjp_method``, or ``None``.

        ``None`` means the subclass declares no VJP unrolling mode, which the
        driver treats as "windowing support unverified" and refuses -- rather
        than assuming multi-step. Every shipped algorithm sets the attribute.
        """
        return getattr(self, 'vjp_method', None)

    def _split_state(self) -> None:
        # --- the state separation --- #
        #
        # [NOTE]
        #
        # The `ETraceGraphExecutor` and the following states suggests that
        # `ETraceAlgorithm` depends on the states we created in the
        # `ETraceGraphExecutor`, including:
        #
        #   - the weight states, which is invariant during the training process
        #   - the hidden states, the recurrent states, which may be changed between different training epochs
        #   - the other states, which may be changed between different training epochs
        # ``FlattedDict.split`` returns one ``FlattedDict`` per filter (the
        # stubs only promise a ``NestedDict``)
        (
            self._param_states,
            self._hidden_states,
            self._other_states
        ) = cast(
            Tuple[brainstate.util.FlattedDict, brainstate.util.FlattedDict, brainstate.util.FlattedDict],
            self.graph.module_info.retrieved_model_states.split(brainstate.ParamState, brainstate.HiddenState, ...),
        )

    def compile_graph(self, *args: Any) -> None:
        r"""
        Compile the eligibility trace graph of the relationship between etrace weights, states and operators.

        The compilation process includes:

        - building the etrace graph
        - separating the states
        - initializing the etrace states

        Parameters
        ----------
        *args
            The input arguments.
        """

        # ``vmap_new_states`` / ``vmap2_new_states`` run an eager *discovery
        # probe* that executes the surrounding ``init`` (including this call)
        # once against throwaway, un-batched states before the real mapped
        # pass. Compiling there would bind the executor to those probe states
        # (which are discarded and left untagged), so the subsequent
        # ``brainstate.nn.Vmap(..., vmap_states='new')`` would not cover them
        # and writing a batched value raises ``BatchAxisError``. Defer to the
        # real mapped pass, which creates the 'new'-tagged batched states.
        _in_probe = getattr(brainstate.transform, 'in_new_state_probe', None)
        if _in_probe is not None and _in_probe():
            return

        if not self.is_compiled:
            # --- invalidate cached state splits --- #
            self._param_states = None
            self._hidden_states = None
            self._other_states = None

            # --- the model etrace graph -- #
            self.graph_executor.compile_graph(*args)

            # Structured scan descent (Phase 4): relations discovered inside
            # a descended scan body need a per-substep trace fold, and
            # hidden groups descended from a scan body carry a leading
            # substep axis on their Jacobians — both only handled by
            # algorithms declaring ``_supports_scan_descent = True``. A
            # descended *group* can exist without any descended relation
            # (all body weights routed through plain ops), so check both.
            # Gate here — after the graph is built, before any trace state
            # is initialized against it.
            length = descended_scan_length(self.graph)
            if length is not None and not getattr(self, '_supports_scan_descent', False):
                # Engines whose refusal has an axis-level reason (rather than
                # merely missing support) state it via this hook, so the message
                # names the coordinate instead of only the mechanism.
                reason = getattr(self, '_scan_descent_refusal_reason', None)
                raise NotImplementedError(
                    f'{type(self).__name__} does not support structured scan '
                    f'descent yet (an ETP relation or hidden group was '
                    f'discovered inside the body of a length-{length} scan). Use '
                    f'an algorithm that supports scan descent '
                    f'({" or ".join(DESCENT_ALGORITHMS)}), or unroll the '
                    f'scan with ControlFlowPolicy(scan_unroll_limit={length}) '
                    f'(compile time grows with the length).'
                    + (f' {reason}' if reason else '')
                )

            # --- the initialization of the states --- #
            self.init_etrace_state(*args)

            # mark the graph is compiled
            self.is_compiled = True

    @property
    def path_to_states(self) -> brainstate.util.FlattedDict:
        """
        Get the path to the states.

        Returns
        -------
        brainstate.util.FlattedDict[Path, brainstate.State]
            The mapping from path to states.
        """
        return self.graph_executor.path_to_states

    @property
    def state_id_to_path(self) -> Dict[int, Path]:
        """
        Get the state ID to the path.

        Returns
        -------
        Dict[int, Path]
            The mapping from state ID to path.
        """
        return self.graph_executor.state_id_to_path

    def show_graph(
        self,
        verbose: bool = True,
        return_msg: bool = False,
    ) -> None | str:
        """Display the eligibility-trace graph.

        Delegates to :meth:`ETraceGraphExecutor.show_graph`.

        Parameters
        ----------
        verbose : bool, optional
            If True (default), print the summary to stdout.
        return_msg : bool, optional
            If True, return the summary string. Default False.

        Returns
        -------
        None or str
            The summary string if ``return_msg`` is True, else None.
        """
        return self.graph_executor.show_graph(verbose=verbose, return_msg=return_msg)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """
        Update the model and the eligibility trace states.

        Parameters
        ----------
        *args
            The input arguments.
        **kwargs
            Per-call options forwarded to :meth:`update`. Not model inputs: the
            model's forward call receives ``*args`` only. Used by axes that take
            a per-call auxiliary signal, e.g. ``learning_signal='modulatory'``
            accepts ``modulator=``.

        Returns
        -------
        Any
            The output of the update method.
        """
        return self.update(*args, **kwargs)

    def update(self, *args: Any, **kwargs: Any) -> Any:
        """
        Update the model and the eligibility trace states.

        Parameters
        ----------
        *args
            The input arguments.
        **kwargs
            Per-call options, not model inputs. See ``__call__``.

        Returns
        -------
        Any
            The model output.

        Raises
        ------
        NotImplementedError
            This method must be implemented by subclasses.
        """
        raise NotImplementedError

    def init_etrace_state(self, *args: Any, **kwargs: Any) -> None:
        """
        Initialize the eligibility trace states of the etrace algorithm.

        This method is needed after compiling the etrace graph. See `.compile_graph()` for the details.

        Parameters
        ----------
        *args
            The positional arguments.
        **kwargs
            The keyword arguments.

        Raises
        ------
        NotImplementedError
            This method must be implemented by subclasses.
        """
        raise NotImplementedError

    def get_etrace_of(self, weight: brainstate.ParamState | Path) -> Any:
        """
        Get the eligibility trace of the given weight.

        Parameters
        ----------
        weight : brainstate.ParamState | Path
            The parameter weight or path to the weight.

        Returns
        -------
        Any
            The eligibility trace.

        Raises
        ------
        NotImplementedError
            This method must be implemented by subclasses.
        """
        raise NotImplementedError
