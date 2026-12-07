"""PID with a filtered derivative on the measurement and clamping anti-windup.

The PID is the shared loop (src/sim/loop.py) with the block u_PD = K_p·e + K_d·ė. The derivative
filter, the clamped integrator, the m₀·g feedforward and the saturation to [0, 36.772] N are the
loop's, identical for every controller; K_i plays the loop's K_I. Nothing here reshapes a parameter.
"""

from __future__ import annotations

from src.sim.loop import Block, SharedLoop

PID_PARAMS = ("K_p", "K_i", "K_d", "T_f")  # the pid.yaml bounds order


def pid_block(K_p, K_d) -> Block:
    """The PID's block: u_PD = K_p·e + K_d·ė, element-wise; K_p and K_d are floats or (C, 1) arrays."""

    def block(e, edot):
        return K_p * e + K_d * edot

    return block


def make_pid(ctx, params, lane_shape) -> SharedLoop:
    """The PID arm's controller: params maps each of PID_PARAMS to a float or a (C, 1) array."""
    return SharedLoop(ctx, pid_block(params["K_p"], params["K_d"]),
                      K_I=params["K_i"], T_f=params["T_f"], lane_shape=lane_shape)
