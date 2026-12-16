#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

import tensorflow as tf



@tf.function
def compute_heat_refreeze_tf(
    frac_refreezing : tf.Tensor,
    omega: tf.Tensor,
    L_ice: tf.Tensor,
) -> tf.Tensor:
    """
    TensorFlow function to compute the heat released by the refreezing

    Args:
        frac_refreezing : Fraction of the percolating that refreeze
        omega : liquid water content.
        L_ice : Latent heat of fusion for ice (J kg^-1).

    Returns:
        Heat released by refreezing (J kg^-1 yr^-1).
    """
  
    return omega*frac_refreezing*L_ice


def compute_firn_depth(
    depth_firn: float,
    mask_above_ela: tf.Tensor,
    exponent: float = 2.0,
) -> tf.Tensor:
    """
    Compute a spatially varying firn thickness.

    The firn thickness reaches `depth_firn` in the interior of
    `mask_above_ela` and smoothly decreases towards zero at its boundary.

    Parameters
    ----------
    depth_firn : float
        Maximum firn thickness [m].

    mask_above_ela : tf.Tensor
        2D boolean mask defining the horizontal extent of the firn.
        Shape: (nx, ny).

    exponent : float, optional
        Controls the shape of the firn lens.

        exponent = 1:
            approximately linear decrease towards the boundary.

        exponent > 1:
            flatter interior and sharper decrease near the boundary.

        exponent < 1:
            faster decrease near the centre and smoother tail.

    Returns
    -------
    firn_depth : tf.Tensor
        2D spatially varying firn thickness [m].
        Shape: (nx, ny).
    """

    mask = tf.cast(mask_above_ela, tf.float32)

    # ------------------------------------------------------------------
    # Identify the boundary of the mask
    # ------------------------------------------------------------------

    # A pixel is on the boundary if at least one of its 8 neighbours
    # is outside the mask.
    outside = 1.0 - mask

    neighbour_outside = tf.nn.max_pool2d(
        outside[None, ..., None],
        ksize=3,
        strides=1,
        padding="SAME",
    )[0, ..., 0]

    boundary = mask * neighbour_outside

    # ------------------------------------------------------------------
    # Compute an approximate distance to the boundary.
    #
    # We progressively erode the mask. Each erosion corresponds to
    # approximately one grid cell of distance.
    # ------------------------------------------------------------------

    distance = tf.zeros_like(mask)

    current = mask

    max_steps = tf.cast(
        tf.maximum(tf.shape(mask)[0], tf.shape(mask)[1]),
        tf.int32,
    )

    step = tf.constant(0, dtype=tf.int32)

    def condition(step, current, distance):
        return tf.logical_and(
            step < max_steps,
            tf.reduce_any(current > 0),
        )

    def body(step, current, distance):

        # Pixels which are removed by this erosion layer.
        eroded_outside = tf.nn.max_pool2d((1.0 - current)[None, ..., None],ksize=3,strides=1,padding="SAME")[0, ..., 0]

        next_current = current * (1.0 - eroded_outside)

        layer = tf.cast(
            tf.logical_and(current > 0,next_current <= 0),tf.float32)

        distance = tf.where(layer > 0,tf.cast(step + 1, tf.float32),distance)

        return step + 1, next_current, distance

    _, _, distance = tf.while_loop(
        condition,
        body,
        [step, current, distance],
    )

    # ------------------------------------------------------------------
    # Normalize the distance
    # ------------------------------------------------------------------

    max_distance = tf.reduce_max(distance)

    normalized_distance = tf.where(max_distance > 0,distance / max_distance,tf.zeros_like(distance))

    # ------------------------------------------------------------------
    # Apply the lens shape
    # ------------------------------------------------------------------

    firn_depth = (tf.cast(depth_firn, tf.float32)* tf.pow(normalized_distance, exponent)* mask)

    return firn_depth
