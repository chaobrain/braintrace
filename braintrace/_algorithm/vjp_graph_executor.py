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
# Copyright: 2024, Chaoming Wang
# Date: 2024-04-03
#
# ==============================================================================
#
# Refinement History:
#   [2024-04-03] Created
#   [2024-04-06] Added the traceback information for the error messages.
#   [2024-04-16] Changed the "op" in the "HiddenWeightOpTracer" to "JaxprEqn".
#                Added the support for the "pjit" operator.
#   [2024-05] Add the support for vjp_time == 't_minus_1'
#   [2024-06] Conditionally support control flows, including `scan`, `while`, and `cond`
#   [2024-09] version 0.0.2
#   [2024-11-22] compatible with `brainstate>=0.1.0` (#17)
#   [2024-11-23] Add the support for vjp_time_ahead > 1, it can combine the
#                advantage of etrace learning and backpropagation through time.
#   [2024-11] version 0.0.3, a complete new revision for better model debugging.
#   [2025-02-06]
#       - [x] split into "_etrace_graph_executor.py" and "graph_executor.py"
#
# ==============================================================================

# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import brainstate
import jax.core
import jax.numpy as jnp
import brainunit as u
from brainstate._compatible_import import get_aval
from jax.interpreters import partial_eval as pe
from jax.tree_util import register_pytree_node_class

from braintrace._compatible_imports import Var, jaxpr_constvars, wrap_init
from braintrace._compiler import (
    ControlFlowPolicy,
    DEFAULT_MAX_JACOBIAN_ELEMENTS,
    HiddenGroup,
    HiddenParamOpRelation,
    compile_etrace_graph,
)
from braintrace._input_data import (
    get_single_step_data,
    split_input_data_types,
    merge_data,
    has_multistep_data,
)
from braintrace._misc import (
    etrace_df_key,
    etrace_x_key,
)
from braintrace._state_management import (
    assign_dict_state_values,
    split_dict_states_v2
)
from braintrace._typing import (
    Outputs,
    ETraceVals,
    StateVals,
    ETraceX_Key,
    ETraceDF_Key,
    Hid2WeightJacobian,
    HiddenGroupJacobian,
)
from .graph_executor import ETraceGraphExecutor

# TODO
#
# - [x] The visualization of the etrace graph.
# - [ ] Evaluate whether the `df` is the same for different weights.
#       For example,
#
#          h = f(x1 @ w1 + x2 @ w2)
#
#       The `df` for w1 and w2 are the same, although them have the different weight y.

__all__ = [
    'ETraceVjpGraphExecutor',
]


@register_pytree_node_class
class VjpResiduals:
    """
    The residuals for storing the backward pass data in a VJP function.

    Parameters
    ----------
    jaxpr : Any
        The jaxpr for the backward pass.
    in_tree : Any
        The input tree structure.
    out_tree : Any
        The output tree structure.
    consts : Any
        The constants for the backward pass.
    """

    def __init__(
        self,
        jaxpr: Any,
        in_tree: Any,
        out_tree: Any,
        consts: Any,
    ) -> None:
        self.jaxpr = jaxpr
        self.in_tree = in_tree
        self.out_tree = out_tree
        self.consts = consts

    def __iter__(self) -> Any:
        return iter((self.jaxpr, self.in_tree, self.out_tree, self.consts))

    def tree_flatten(self) -> tuple[Any, Any]:
        return self.consts, (self.jaxpr, self.in_tree, self.out_tree)

    @classmethod
    def tree_unflatten(cls, aux: Any, consts: Any) -> Any:
        jaxpr, in_tree, out_tree = aux
        return cls(jaxpr, in_tree, out_tree, consts)


class ETraceVjpGraphExecutor(ETraceGraphExecutor):
    r"""
    The eligibility trace graph executor for the VJP-based online learning algorithms.

    This class is used for executing the eligibility trace graph for the VJP-based online learning algorithms,
    including:

    - :class:`pp_prop` (aliases ``ES_D_RTRL`` /
      :class:`IODimVjpAlgorithm`) for the
      algorithm with input-output dimensional complexity.
    - :class:`ParamDimVjpAlgorithm` (alias :class:`D_RTRL`) for the algorithm with
      parameter dimensional complexity.

    Parameters
    ----------
    model : brainstate.nn.Module
        The model to build the eligibility trace graph. The models should only define the one-step behavior.
    vjp_method : str, optional
        The method for computing the VJP. It should be either ``"single-step"`` or
        ``"multi-step"``. Default is ``"single-step"``.

        - ``"single-step"``: The VJP is computed at the current time step, i.e.,
          :math:`\partial L^t/\partial h^t`.
        - ``"multi-step"``: The VJP is computed at multiple time steps, i.e.,
          :math:`\partial L^t/\partial h^{t-k}`, where :math:`k` is determined by the
          data input.
    include_recurrent_mixing : bool, optional
        Hidden-group grouping mode for the hidden-to-hidden transition; see
        ``compile_etrace_graph(..., include_recurrent_mixing=...)``.
    sparse_n : int, optional
        SnAp order for ``recurrence_scope='sparse_n'``. Default ``None``.
    snap_max_jacobian_elements : int, optional
        Ceiling on each group's widened block Jacobian, ``P * (K * S) ** 2``
        elements; only consulted when *sparse_n* is given.
    control_flow : ControlFlowPolicy, optional
        Policy governing control-flow canonicalization during graph
        compilation. ``None`` (default) uses
        ``ControlFlowPolicy()``.
    full_jacobian : bool, optional
        Return each group's **full** ``(*varshape, S, *varshape, S)``
        hidden-to-hidden Jacobian instead of its per-position block diagonal.
        Only ``trace_factorization='random_projection'`` consumes this: a rank-1
        estimator of an already-block-diagonal recursion would be strictly worse
        than the recursion itself, so UORO rolls the whole transition. Default
        ``False``.
    include_output_bypass : bool, optional
        Under ``vjp_method='single-step'``, add the exact same-step gradient
        along paths to the output that bypass every new hidden value: of the
        parameters directly, and of the previous hidden values paired with
        the previous eligibility trace. Default ``True``.
    """
    __module__ = 'braintrace'

    def __init__(
        self,
        model: brainstate.nn.Module,
        vjp_method: str = 'single-step',
        include_recurrent_mixing: bool = False,
        sparse_n: Optional[int] = None,
        snap_max_jacobian_elements: int = DEFAULT_MAX_JACOBIAN_ELEMENTS,
        control_flow: Optional[ControlFlowPolicy] = None,
        full_jacobian: bool = False,
        include_output_bypass: bool = True,
    ):
        super().__init__(
            model,
            include_recurrent_mixing=include_recurrent_mixing,
            sparse_n=sparse_n,
            snap_max_jacobian_elements=snap_max_jacobian_elements,
            control_flow=control_flow,
        )

        # the VJP method
        assert vjp_method in ('single-step', 'multi-step'), (
            'The VJP method should be either "single-step" or "multi-step". '
            f'While we got {vjp_method}. '
        )
        self.vjp_method = vjp_method
        # Whether ``_compute_hid2hid_jacobian`` keeps the full transition
        # Jacobian rather than extracting per-position blocks.
        self.full_jacobian = full_jacobian
        # Whether the single-step graph adds the same-step bypass gradients.
        self.include_output_bypass = include_output_bypass

    @property
    def is_single_step_vjp(self) -> bool:
        """
        Whether the VJP method is ``single-step``.

        Returns
        -------
        bool
            Whether the VJP method is ``single-step``.
        """
        return self.vjp_method == 'single-step'

    @property
    def is_multi_step_vjp(self) -> bool:
        """
        Whether the VJP method is ``multi-step``.

        Returns
        -------
        bool
            Whether the VJP method is ``multi-step``.
        """
        return self.vjp_method == 'multi-step'

    def compile_graph(self, *args: Any) -> None:
        r"""
        Building the eligibility trace graph for the model according to the given inputs.

        This is the most important method for the eligibility trace graph. It builds the
        graph for the model, which is used for computing the weight spatial gradients and
        the hidden state Jacobian.

        Parameters
        ----------
        *args
            The positional arguments for the model.
        """

        # process the inputs
        args = get_single_step_data(*args)

        # compile the graph
        self._compiled_graph = compile_etrace_graph(
            self.model, *args,
            include_hidden_perturb=self.is_single_step_vjp,
            include_recurrent_mixing=self.include_recurrent_mixing,
            sparse_n=self.sparse_n,
            snap_max_jacobian_elements=self.snap_max_jacobian_elements,
            control_flow=self.control_flow,
            include_output_bypass=self.include_output_bypass,
        )

    def _compute_hid2weight_jacobian(
        self,
        intermediate_values: Dict[Var, jax.Array]
    ) -> Tuple[
        Dict[ETraceX_Key, jax.Array],
        Dict[ETraceDF_Key, jax.Array]
    ]:
        """
        Computing the weight x and df values for the spatial gradients.

        Parameters
        ----------
        intermediate_values : Dict[Var, jax.Array]
            The intermediate values of the model.

        Returns
        -------
        tuple
            The weight x and df values.

        Notes
        -----
        ``df`` is read off with a single all-ones-tangent :func:`jax.jvp` of
        each relation's ``y -> hidden group`` map (see the ``[ KEY ]`` comment
        in the loop body below). This is *exact* when that map is elementwise
        — the common case where an ETP op output feeds exactly one neuron —
        because the all-ones jvp then returns the map's Jacobian diagonal.

        When a non-elementwise op sits between the weight op and the hidden
        state (e.g. ``conv -> LayerNorm -> IF``), the true ``dh/dy`` is not
        diagonal and the all-ones jvp instead returns its *row sums*. Both
        :class:`~braintrace._algorithm.param_dim_vjp.ParamDimVjpAlgorithm`
        (``D_RTRL``) and
        :class:`~braintrace._algorithm.io_dim_vjp.IODimVjpAlgorithm`
        (``pp_prop`` / ``ES_D_RTRL``) consume this ``df`` as their
        :math:`\\mathbf{D}_f^t` term, so the approximation is shared by both
        algorithm families: for a mean-subtracting (shift-invariant) op the
        row sums happen to be exactly zero — the correct answer, since such
        an op has no eligibility gradient to give upstream — but a
        variance-style normalization computed with ``use_fast_variance=True``
        leaves a small float32 residual instead of an exact zero, which
        downstream recurrence/solve contractions can amplify. Prefer
        ``use_fast_variance=False`` on any normalization layer that feeds an
        ETP-traced op.
        """

        # the weight x
        xs = {}
        for relation in self.graph.hidden_param_op_relations:
            if relation.x_var is not None:
                ctx = relation.control_flow_context
                x = etrace_x_key(relation.x_var)
                if ctx is not None and not ctx.lifted:
                    # descended relation: ``x_var`` is body-scoped; its
                    # runtime value is the stacked ys output (leading substep
                    # axis L) hoisted by the scan-descent pass.
                    xs[x] = intermediate_values[
                        ctx.scan.stacked_var_map[relation.x_var]]
                else:
                    # a flat relation, or one lifted into a descended scan
                    # (#211): ``x_var`` is outer, constant over the substeps
                    xs[x] = intermediate_values[relation.x_var]

        # the weight df
        dfs = {}
        for relation in self.graph.hidden_param_op_relations:
            ctx = relation.control_flow_context
            if ctx is not None:
                # Descended relation (structured scan descent, Phase 4): the
                # ``y -> hidden group`` map and its constvars are body-scoped
                # per-substep values; read them through the stacked ys
                # (leading axis L) and vmap the same all-ones-tangent jvp the
                # flat path uses over the substep axis. Downstream, the
                # algorithm's substep fold consumes the extra leading axis.
                m = ctx.scan.stacked_var_map
                cvars = list(dict.fromkeys(
                    v for j in relation.y_to_hidden_group_jaxprs
                    for v in jaxpr_constvars(j, 1)))
                c_stacks = tuple(intermediate_values[m[v]] for v in cvars)

                def _one_substep(
                    y_t: jax.Array,
                    c_ts: Tuple[jax.Array, ...],
                    _rel: HiddenParamOpRelation = relation,
                    _cvars: list[Var] = cvars,
                ) -> Tuple[jax.Array, ...]:
                    env = dict(zip(_cvars, c_ts))

                    def _y2h(y_val: jax.Array) -> Any:
                        return _rel.y_to_hidden_groups(
                            y_val, env, concat_hidden_vals=True)

                    _, tans = jax.jvp(_y2h, (y_t,), (u.math.ones_like(y_t),))
                    return tuple(tans)

                if not ctx.lifted:
                    y_stack = intermediate_values[m[relation.y_var]]
                    tangents = jax.vmap(_one_substep)(y_stack, c_stacks)
                else:
                    # lifted from outside the scan (#211): ``y`` is outer,
                    # one value for all substeps; the map's constvars are
                    # per-substep body values
                    y_val = intermediate_values[relation.y_var]
                    if c_stacks:
                        tangents = jax.vmap(_one_substep, in_axes=(None, 0))(y_val, c_stacks)
                    else:
                        tangents = tuple(
                            u.math.broadcast_to(t, (ctx.scan.length,) + tuple(t.shape))
                            for t in _one_substep(y_val, ()))
                for tangent, group in zip(tangents, relation.hidden_groups):
                    dfs[etrace_df_key(relation.y_var, group.index)] = tangent
                continue
            y = intermediate_values[relation.y_var]

            #
            # [ KEY ]
            #
            # ``df`` is the diagonal instantaneous Jacobian ``dh_i/dy_i`` of the
            # ``y -> hidden group`` map, read off with a single ``jax.jvp`` carrying
            # an all-ones tangent.
            #
            # When that map is *elementwise* (the common case: an op output feeds
            # exactly one neuron, e.g. conv/dense -> spiking neuron) the Jacobian is
            # diagonal and the all-ones jvp returns that diagonal exactly.
            #
            # When a non-elementwise op sits between the weight op and the neuron
            # (e.g. LayerNorm: ``conv -> LayerNorm -> IF``) the Jacobian is no
            # longer diagonal and the all-ones jvp returns its *row sums*. The
            # param-dim trace cannot represent a non-diagonal ``dh/dy``, so this is
            # the chosen approximation: for a mean-subtracting (shift-invariant) op
            # the row sums are *exactly* zero — the upstream op simply does not get
            # an eligibility gradient through the norm. That exactness matters: a
            # norm computed with ``use_fast_variance=True`` (``E[x^2]-E[x]^2``)
            # leaves a float32 residual here instead of zero which, under
            # ``Vmap(vmap_states='new')``, the recurrent trace and the large
            # ``rsqrt(var+eps)`` factor amplify into an overflow. Build norm layers
            # feeding an etrace op with ``use_fast_variance=False``.
            #
            def _y_to_hidden(y_val: Any, _rel: Any = relation) -> Any:
                return _rel.y_to_hidden_groups(
                    y_val, intermediate_values, concat_hidden_vals=True,
                )

            _, hidden_group_tangents = jax.jvp(
                _y_to_hidden, (y,), (u.math.ones_like(y),)
            )

            for tangent, group in zip(hidden_group_tangents, relation.hidden_groups):
                dfs[etrace_df_key(relation.y_var, group.index)] = tangent

        # all x and df values
        return jax.lax.stop_gradient(xs), jax.lax.stop_gradient(dfs)

    def _compute_hid2hid_jacobian(
        self,
        intermediate_values: Dict[Var, jax.Array]
    ) -> HiddenGroupJacobian:
        """
        Computing the hidden group-to-hidden group Jacobian according to the given intermediate values.

        Parameters
        ----------
        intermediate_values : Dict[Var, jax.Array]
            The intermediate values of the model.

        Returns
        -------
        HiddenGroupJacobian
            The hidden group-to-hidden group Jacobian.
        """

        hid2hid_jacobian = []
        group: HiddenGroup
        for group in self.graph.hidden_groups:

            if group.descent is not None:
                if self.full_jacobian:
                    # The descent path analyses a body transition with
                    # include_recurrent_mixing=False unconditionally, so a "full"
                    # Jacobian computed here would be full of nothing: exactly the
                    # mixing the caller asked for would be missing. Refuse rather
                    # than hand back a silently diagonal rule. The algorithm-level
                    # gate (``_supports_scan_descent``) normally fires first; this
                    # is the backstop for a hand-built executor.
                    raise NotImplementedError(
                        'full_jacobian=True is not available for a hidden group '
                        f'descended into a scan (group {group.index}): the '
                        'descent path builds its transition with '
                        'include_recurrent_mixing=False, so the full Jacobian '
                        'would omit the recurrent mixing that asking for it was '
                        "meant to keep. Use recurrence_scope='diagonal', or keep "
                        'the recurrent weights outside the scan body.'
                    )
                # Descended group (structured scan descent, Phase 4): the
                # transition jaxpr is body-scoped (one substep); its inputs
                # are the stacked substep-entry hidden values and transition
                # constants (leading axis L). vmap the per-substep diagonal
                # Jacobian; result carries a leading substep axis consumed by
                # the algorithm's fold.
                m = group.descent.scan.stacked_var_map
                h_stacks = tuple(
                    intermediate_values[m[v]]
                    for v in group.descent.body_hidden_invars)
                c_stacks = tuple(
                    intermediate_values[m[v]]
                    for v in group.transition_jaxpr_constvars)

                def _one_substep(
                    h_ts: Tuple[jax.Array, ...],
                    c_ts: Tuple[jax.Array, ...],
                    _g: HiddenGroup = group,
                ) -> Any:
                    return _g.diagonal_jacobian(list(h_ts), list(c_ts))

                hid2hid_jacobian.append(jax.vmap(_one_substep)(h_stacks, c_stacks))
                continue

            # data for jacobian computation
            hidden_vals = [intermediate_values[v] for v in group.hidden_invars]
            input_vals = [intermediate_values[v] for v in group.transition_jaxpr_constvars]

            # compute the jacobian
            if self.full_jacobian:
                jac = group.full_jacobian(hidden_vals, input_vals)
            else:
                jac = group.diagonal_jacobian(hidden_vals, input_vals)
            hid2hid_jacobian.append(jac)

        return jax.lax.stop_gradient(hid2hid_jacobian)

    def solve_h2w_h2h_jacobian(
        self,
        *args: Any,
        etrace_stepper: Optional[Callable] = None,
        init_etrace: Any = None,
    ) -> Tuple[
        Outputs,
        ETraceVals,
        StateVals,
        Hid2WeightJacobian,
        HiddenGroupJacobian,
        Any,
    ]:
        r"""
        Solving the hidden-to-weight and hidden-to-hidden Jacobian according to the given inputs and parameters.

        This function is typically used for computing the forward propagation of hidden-to-weight Jacobian.

        Parameters
        ----------
        *args
            The positional arguments for the model.
        etrace_stepper : Callable, optional
            A per-step eligibility-trace update callback with signature
            ``(etrace_carry, (x_dict, df_dict, diag_list)) -> (new_carry, None)``.
            When provided together with multi-step input, the trace roll is fused
            into the model-forward scan (single loop, no stacked Jacobians) and the
            final trace is returned in the last slot. When ``None`` (default), the
            per-step Jacobians are stacked and returned as before.
        init_etrace : Any, optional
            The initial eligibility-trace carry, threaded through the scan when
            ``etrace_stepper`` is given. Ignored otherwise.

        Returns
        -------
        tuple
            The outputs, hidden states, other states, the spatial gradients of the
            weights, the hidden-to-hidden Jacobian, and the final eligibility trace.
            When ``etrace_stepper`` is given the two Jacobian slots are ``None`` and
            the last slot holds the fused trace; otherwise the last slot is ``None``.
            Return the single-step results if inputs do not contain multiple-step data,
            otherwise return the multi-step data.

        Notes
        -----
        For the state transition function :math:`y, h^t = f(h^{t-1}, \theta, x)`, this function aims
        to solve:

        1. The function output :math:`y`.
        2. The updated hidden states :math:`h^t`.
        3. The Jacobian matrix of hidden-to-weight, i.e., :math:`\partial h^t / \partial \theta^t`.
        4. The Jacobian matrix of hidden-to-hidden, i.e., :math:`\partial h^t / \partial h^{t-1}`.
        """

        input_is_multi_step = has_multistep_data(*args)

        # --- split the states and state values --- #
        (
            etrace_params,
            etrace_states,
            non_etrace_params,
            other_states
        ) = split_dict_states_v2(self.states)

        etrace_param_vals = {path: st.value for path, st in etrace_params.items()}
        etrace_state_vals = {path: st.value for path, st in etrace_states.items()}
        non_etrace_param_vals = {path: st.value for path, st in non_etrace_params.items()}
        other_state_vals = {path: st.value for path, st in other_states.items()}

        # --- processing the inputs information --- #
        (
            args_single_step,
            args_multi_steps,
            tree_def,
        ) = split_input_data_types(*args)

        # --- call the model --- #

        def scan_fn(carray: Any, single_step_of_multistep_arg: Any) -> Any:
            args_ = merge_data(tree_def, single_step_of_multistep_arg, args_single_step)

            _etrace_state_vals, _oth_state_vals, _etrace_carry = carray
            # use "restore_value" to recover the hidden states
            # this keeps the reading/writing operations as
            # the same as the original model
            for path, val in _etrace_state_vals.items():
                self.path_to_states[path].restore_value(val)
            for path, val in _oth_state_vals.items():
                self.path_to_states[path].restore_value(val)
            for path, val in non_etrace_param_vals.items():
                self.path_to_states[path].restore_value(val)
            for path, val in etrace_param_vals.items():
                self.path_to_states[path].restore_value(val)

            (
                out,
                _etrace_state_vals,
                _oth_state_vals,
                temps
            ) = self.graph.module_info.jaxpr_call(*args_)

            # compute the hidden-to-weight Jacobian
            hid2weight_jac = self._compute_hid2weight_jacobian(temps)

            # compute the hidden-to-hidden Jacobian
            hid2hid_jac = self._compute_hid2hid_jacobian(temps)

            if etrace_stepper is None:
                # legacy path: stack the per-step Jacobians for a downstream scan.
                return (_etrace_state_vals, _oth_state_vals, _etrace_carry), (out, hid2weight_jac, hid2hid_jac)

            # fused path: roll the eligibility trace in-loop and drop the Jacobians
            # from the scan outputs. ``stop_gradient`` keeps the trace detached from
            # reverse-AD (the Jacobians are already stop_gradient'd; this also guards
            # the weight values the stepper closes over on the conv/sparse/LoRA path).
            _etrace_carry = jax.lax.stop_gradient(
                etrace_stepper(_etrace_carry, (hid2weight_jac[0], hid2weight_jac[1], hid2hid_jac))[0]
            )
            return (_etrace_state_vals, _oth_state_vals, _etrace_carry), out

        # check the batch size
        if len(args_multi_steps):
            args_dim = [jnp.shape(x)[0] for x in jax.tree.leaves(args_multi_steps)]
            if len(set(args_dim)) != 1:
                raise ValueError(f'The sequence size should be the same for all inputs. But we got {args_dim}.')

        init_carry = (etrace_state_vals, other_state_vals, init_etrace)
        if input_is_multi_step:
            (etrace_state_vals, other_state_vals, etrace_carry), ys = jax.lax.scan(
                scan_fn, init_carry, args_multi_steps
            )
        else:
            (etrace_state_vals, other_state_vals, etrace_carry), ys = scan_fn(init_carry, {})

        if etrace_stepper is None:
            (
                outs_single_or_multi_steps,
                hid2weight_jac_single_or_multi_steps,
                hid2hid_jac_single_or_multi_steps,
            ) = ys
            final_etrace = None
        else:
            outs_single_or_multi_steps = ys
            hid2weight_jac_single_or_multi_steps = None
            hid2hid_jac_single_or_multi_steps = None
            final_etrace = etrace_carry

        # recovering the other non-etrace weights, although the weights are not changed
        assign_dict_state_values(non_etrace_params, non_etrace_param_vals, write=False)
        assign_dict_state_values(etrace_params, etrace_param_vals, write=False)

        # return the results
        return (
            outs_single_or_multi_steps,
            etrace_state_vals,
            other_state_vals,
            hid2weight_jac_single_or_multi_steps,
            hid2hid_jac_single_or_multi_steps,
            final_etrace,
        )

    def solve_h2w_h2h_l2h_jacobian(
        self,
        *args: Any,
        etrace_stepper: Optional[Callable] = None,
        init_etrace: Any = None,
    ) -> Tuple[
        Outputs,
        ETraceVals,
        StateVals,
        Hid2WeightJacobian,
        HiddenGroupJacobian,
        VjpResiduals,
        Any,
    ]:
        r"""
        Solving the hidden-to-weight and hidden-to-hidden Jacobian and the VJP transformed loss-to-hidden
        gradients according to the given inputs.

        This function is typically used for computing both the forward propagation of hidden-to-weight Jacobian
        and the loss-to-hidden gradients at the current time-step.

        Parameters
        ----------
        *args
            The positional arguments for the model.
        etrace_stepper : Callable, optional
            A per-step eligibility-trace update callback with signature
            ``(etrace_carry, (x_dict, df_dict, diag_list)) -> (new_carry, None)``.
            When provided together with multi-step input, the trace roll is fused
            into the over-time scan (so the per-step Jacobians are never stacked)
            and the final trace is returned in the last slot instead. The callback
            and ``init_etrace`` are captured by closure, not passed to ``jax.vjp``,
            so they never participate in reverse-mode differentiation.
        init_etrace : Any, optional
            The initial eligibility-trace carry, threaded through the scan when
            ``etrace_stepper`` is given. Ignored otherwise.

        Returns
        -------
        tuple
            The outputs, hidden states, other states, the spatial gradients of the
            weights, the hidden-to-hidden Jacobian, the residuals, and the final
            eligibility trace. When ``etrace_stepper`` is given the two Jacobian
            slots are ``None`` and the last slot holds the fused trace; otherwise
            the last slot is ``None``.

        Notes
        -----
        Particularly, this function aims to solve:

        1. The Jacobian matrix of hidden-to-weight. That is,
           :math:`\partial h / \partial w`, where :math:`h` is the hidden state and :math:`w` is the weight.
        2. The Jacobian matrix of hidden-to-hidden. That is,
           :math:`\partial h / \partial h`, where :math:`h` is the hidden state.
        3. The partial gradients of the loss with respect to the hidden states.
           That is, :math:`\partial L / \partial h`, where :math:`L` is the loss and :math:`h` is the hidden state.
        """
        input_is_multi_step = has_multistep_data(*args)

        if self.is_single_step_vjp and input_is_multi_step:
            raise NotImplementedError(
                'When the VJP method is "single-step", '
                'we only support the input data that is at a single time step, '
                'while we got the data at multiple time steps. \n'
                'This design is to ensure the correctness of the VJP gradient '
                'computation of hidden states.'
            )

        # ---------------------- [Part 1] ----------------------
        # weights, hidden, and states information
        # for VJP computation
        # ------------------------------------------------------

        #  [KEY]
        #  The most important assumption here is
        #  that the weight values (including etrace weights and normal param weights) are not changed

        # split the states, got initial hidden and weight values

        (
            etrace_param_states,
            etrace_hidden_states,
            non_etrace_param_states,
            other_states
        ) = split_dict_states_v2(self.states)

        if self.is_single_step_vjp:
            assert self.graph.hidden_perturb is not None
            # The parameters stay constants of the step: their through-hidden
            # credit comes from the eligibility trace. Only the parameters
            # whose path to an output bypasses every new hidden value are
            # differentiated, and only through their bypass copies (#185).
            bypass_paths = tuple(self.graph.hidden_perturb.bypass_param_paths)
            etrace_param_vals = {path: etrace_param_states[path].value for path in bypass_paths}
            hidden_perturbs = self.graph.hidden_perturb.init_perturb_data()
            etrace_weight_vals_restore = {path: st.value for path, st in etrace_param_states.items()}
            # Likewise the previous hidden values whose path to an output
            # bypasses every new hidden value: their cotangent is the bypass
            # learning signal ``dL^t/dh^{t-1}`` paired with ``e^{t-1}``.
            hidden_bypass_vals = {
                path: etrace_hidden_states[path].value
                for path in self.graph.hidden_perturb.bypass_hidden_paths
            }

        else:
            etrace_param_vals = {path: st.value for path, st in etrace_param_states.items()}
            etrace_weight_vals_restore = {k: v for k, v in etrace_param_vals.items()}
            hidden_perturbs = []
            hidden_bypass_vals = {}

        non_etrace_param_vals = {path: st.value for path, st in non_etrace_param_states.items()}
        etrace_state_vals = {path: st.value for path, st in etrace_hidden_states.items()}
        other_state_vals = {path: st.value for path, st in other_states.items()}

        def fun_for_vjp(
            inputs: Any,  # functional inputs, original inputs
            etrace_hidden_vals_: Any,  # etrace hidden states
            non_etrace_param_vals_: Any,  # non-etrace weights
            etrace_param_vals_: Any,  # etrace weights
            oth_state_vals_: Any,  # other states
            perturb_vals_: Any,  # hidden perturbations, useful when computing \partial L / \partial h
            hidden_bypass_vals_: Any,  # copies of the bypass hidden states' previous values
        ) -> Any:
            # assign state values (single-step: the parameter values are fed
            # to the bypass copies only, see ``call_hidden_perturb`` below)
            if len(etrace_param_vals_) > 0 and not self.is_single_step_vjp:
                assign_dict_state_values(etrace_param_states, etrace_param_vals_, write=False)
            assign_dict_state_values(etrace_hidden_states, etrace_hidden_vals_, write=False)
            assign_dict_state_values(non_etrace_param_states, non_etrace_param_vals_, write=False)
            assign_dict_state_values(other_states, oth_state_vals_, write=False)

            # get state values by the "stateful_model", to preserve the order of states
            old_state_vals = [st.value for st in self.graph.module_info.compiled_model_states]

            # calling the function
            if self.is_single_step_vjp:
                assert self.graph.hidden_perturb is not None, (
                    'The hidden_perturb should not be None '
                    'when the vjp method is "single-step".'
                )

                (
                    out, _etrace_state_vals, _oth_state_vals, temps
                ) = self.graph.call_hidden_perturb(
                    inputs,
                    perturb_vals_,
                    old_state_vals,
                    [
                        leaf
                        for path in self.graph.hidden_perturb.bypass_param_paths
                        for leaf in jax.tree.leaves(etrace_param_vals_[path])
                    ],
                    [
                        leaf
                        for path in self.graph.hidden_perturb.bypass_hidden_paths
                        for leaf in jax.tree.leaves(hidden_bypass_vals_[path])
                    ],
                )

            else:
                assert len(perturb_vals_) == 0, (
                    'The hidden perturbations should be empty '
                    'when the vjp method is "multi-step".'
                )

                (
                    out, _etrace_state_vals, _oth_state_vals, temps
                ) = self.graph.module_info.jaxpr_call(*inputs, old_state_vals=old_state_vals)

            # --- compute the hidden-to-weight Jacobian --- #
            hid2weight_jac = self._compute_hid2weight_jacobian(temps)

            # --- compute the hidden-to-hidden Jacobian --- #
            hid2hid_jac = self._compute_hid2hid_jacobian(temps)

            return out, _etrace_state_vals, _oth_state_vals, hid2weight_jac, hid2hid_jac

        # ---------------------- [Part 2.1] ----------------------
        # Scan VJP function over multiple time steps
        # --------------------------------------------------------

        # In the following variable names, the suffix "_ss" means "single-step",
        # and the suffix "_ms" means "multi-step".

        def scan_over_multiple_steps(
            inputs_single_or_multi: Dict,  # the inputs for single/multiple time steps
            hidden_vals_ss: Any,  # the initial hidden states
            non_etrace_weight_vals_ss: Any,  # the non-etrace weights
            etrace_weight_vals_ss: Any,  # the etrace weights
            other_vals_ss: Any,  # the initial other states
            hidden_perturbs_ss: Any,  # the hidden perturbations, only used when is_single_step_vjp is True
            hidden_bypass_vals_ss: Any,  # the bypass hidden copies, only used when is_single_step_vjp is True
        ) -> Any:

            # processing the inputs information
            args_single_step, args_multi_steps, tree_def = split_input_data_types(*inputs_single_or_multi)
            assert len(args_multi_steps), 'The inputs should contain at least one multi-step data.'

            # check the batch size
            args_dim = [jnp.shape(x)[0] for x in jax.tree.leaves(args_multi_steps)]
            if len(set(args_dim)) != 1:
                raise ValueError(f'The sequence size should be the same for all inputs. But we got {args_dim}.')

            # scan function
            def scan_fn(carray: Any, x_ss: Dict) -> Any:
                args_ss = merge_data(tree_def, x_ss, args_single_step)

                hidden_vals_iter, other_vals_iter, etrace_carry_iter = carray
                (
                    out,
                    hidden_vals_iter,
                    other_vals_iter,
                    hid2weight_jac,
                    hid2hid_jac
                ) = fun_for_vjp(
                    args_ss,
                    hidden_vals_iter,
                    non_etrace_weight_vals_ss,
                    etrace_weight_vals_ss,
                    other_vals_iter,
                    hidden_perturbs_ss,
                    hidden_bypass_vals_ss,
                )

                if etrace_stepper is None:
                    return (
                        (hidden_vals_iter, other_vals_iter, etrace_carry_iter),
                        (out, hid2weight_jac, hid2hid_jac)
                    )

                # fused path: roll the eligibility trace in-loop (detached) and drop
                # the per-step Jacobians from the scan outputs.
                etrace_carry_iter = jax.lax.stop_gradient(
                    etrace_stepper(etrace_carry_iter, (hid2weight_jac[0], hid2weight_jac[1], hid2hid_jac))[0]
                )
                return (hidden_vals_iter, other_vals_iter, etrace_carry_iter), out

            # scan over multiple time steps
            (
                (hidden_vals_ss, other_vals_ss, etrace_carry_ss),
                ys
            ) = jax.lax.scan(scan_fn, (hidden_vals_ss, other_vals_ss, init_etrace), args_multi_steps)

            aux: Tuple[Any, ...]
            if etrace_stepper is None:
                _outs_multi_steps, _hid2weight_jac_multi_steps, _hid2hid_jac_multi_steps = ys
                aux = (_hid2weight_jac_multi_steps, _hid2hid_jac_multi_steps)
            else:
                _outs_multi_steps = ys
                aux = (etrace_carry_ss,)

            return (
                (
                    _outs_multi_steps,
                    hidden_vals_ss,
                    other_vals_ss
                ),
                aux
            )

        # ---------------------- [Part 2.2] ----------------------
        # Scan VJP function over single time step
        # --------------------------------------------------------

        def call_over_single_step(
            inputs_single_or_multi: Dict,  # the inputs for single/multiple time steps
            hidden_vals_ss: Any,  # the initial hidden states
            non_etrace_weight_vals_ss: Any,  # the non-etrace weights
            etrace_weight_vals_ss: Any,  # the etrace weights
            other_vals_ss: Any,  # the initial other states
            hidden_perturbs_ss: Any,  # the hidden perturbations, only used when is_single_step_vjp is True
            hidden_bypass_vals_ss: Any,  # the bypass hidden copies, only used when is_single_step_vjp is True
        ) -> Any:
            (
                out,
                hidden_vals_iter,
                other_vals_iter,
                hid2weight_jac,
                hid2hid_jac
            ) = fun_for_vjp(
                inputs_single_or_multi,
                hidden_vals_ss,
                non_etrace_weight_vals_ss,
                etrace_weight_vals_ss,
                other_vals_ss,
                hidden_perturbs_ss,
                hidden_bypass_vals_ss,
            )
            return (
                (out, hidden_vals_iter, other_vals_iter),
                (hid2weight_jac, hid2hid_jac)
            )

        # ---------------------- [Part 3] ------------------------
        # Compile the AutoGrad of the VJP function that over time
        # into the residual jaxpr representation
        # ---------------------------------------------------------

        # format VJP calling, compile the autograd information into the residual jaxpr representation
        # so that it can be computed when they are needed.
        (
            (
                out_single_or_multi_steps,
                etrace_state_vals,
                other_state_vals
            ),
            f_vjp,
            aux,
        ) = jax.vjp(
            (scan_over_multiple_steps if input_is_multi_step else call_over_single_step),  # the function
            args,  # the inputs (multiple/single time)
            etrace_state_vals,  # the inputs (single time)
            non_etrace_param_vals,  # the inputs (single time)
            etrace_param_vals,  # the inputs (single time)
            other_state_vals,  # the inputs (single time)
            hidden_perturbs,  # the inputs (single time)
            hidden_bypass_vals,  # the inputs (single time)
            has_aux=True
        )

        # The aux structure depends on whether the trace roll was fused into the
        # over-time scan. Fused (multi-step + stepper): aux = (final_etrace,).
        # Otherwise: aux = (stacked hid2weight_jac, stacked hid2hid_jac).
        fused = etrace_stepper is not None and input_is_multi_step
        hid2weight_jac_single_or_multi_steps: Any
        hid2hid_jac_single_or_multi_steps: Any
        if fused:
            (final_etrace,) = aux
            hid2weight_jac_single_or_multi_steps = None
            hid2hid_jac_single_or_multi_steps = None
        else:
            hid2weight_jac_single_or_multi_steps, hid2hid_jac_single_or_multi_steps = aux
            final_etrace = None

        vjp_cotangent_args = ((out_single_or_multi_steps, etrace_state_vals, other_state_vals),)
        out_flat, out_tree = jax.tree.flatten(vjp_cotangent_args)
        rule, in_tree = jax.api_util.flatten_fun_nokwargs(
            wrap_init(f_vjp, vjp_cotangent_args, {}, 'braintrace_vjp_residual'), out_tree
        )
        out_avals = [get_aval(x).at_least_vspace() for x in out_flat]
        jaxpr, _, consts = pe.trace_to_jaxpr_dynamic(rule, out_avals)
        residual = VjpResiduals(jaxpr, in_tree(), out_tree, consts)

        # ---------------------- [Part 4] ------------------------
        # Recover the weight states values
        # ---------------------------------------------------------

        # recovering other non-etrace weights, although the weights are not changed
        assign_dict_state_values(non_etrace_param_states, non_etrace_param_vals, write=False)
        assign_dict_state_values(etrace_param_states, etrace_weight_vals_restore, write=False)

        return (
            out_single_or_multi_steps,
            etrace_state_vals,
            other_state_vals,
            hid2weight_jac_single_or_multi_steps,
            hid2hid_jac_single_or_multi_steps,
            residual,
            final_etrace,
        )
