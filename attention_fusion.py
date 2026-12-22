import tensorflow.compat.v1 as tf


def attention_fusion(features, scope="attention_fusion"):
    """
    Learn attention weights across input photographs.

    Supported shapes:
      Spatial: [batch, images, height, width, channels]
      Global:  [batch, images, channels]

    Returns:
      fused features (image dimension removed)
      attention weights
    """

    rank = features.shape.ndims

    if rank not in (3, 5):
        raise ValueError(
            "Expected rank 3 (global) or rank 5 (spatial)"
        )

    channels = features.shape.as_list()[-1]

    if channels is None:
        raise ValueError("Channel dimension must be known")

    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):

        # Learn how to score each photograph's features
        kernel = tf.get_variable(
            "kernel",
            shape=[channels, 1],
            initializer=tf.random_normal_initializer(
                stddev=0.01
            )
        )

        bias = tf.get_variable(
            "bias",
            shape=[1],
            initializer=tf.zeros_initializer()
        )

        # Calculate an attention score for every image
        scores = tf.tensordot(
            features,
            kernel,
            axes=[[-1], [0]]
        ) + bias

        # Normalize scores across photographs
        weights = tf.nn.softmax(scores, axis=1)

        # Combine features using learned weights
        fused = tf.reduce_sum(
            features * weights,
            axis=1
        )

        return fused, weights
