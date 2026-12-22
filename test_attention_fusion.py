import numpy as np
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()

from attention_fusion import attention_fusion

tf.reset_default_graph()

# Simulate features from 3 photographs
spatial = tf.placeholder(
    tf.float32,
    shape=[1, 3, 8, 8, 16]
)

global_features = tf.placeholder(
    tf.float32,
    shape=[1, 3, 16]
)

# Test spatial attention
spatial_fused, spatial_weights = attention_fusion(
    spatial,
    scope="spatial_test"
)

# Test global attention
global_fused, global_weights = attention_fusion(
    global_features,
    scope="global_test"
)

rng = np.random.RandomState(42)

spatial_data = rng.randn(
    1, 3, 8, 8, 16
).astype(np.float32)

global_data = rng.randn(
    1, 3, 16
).astype(np.float32)

with tf.Session() as sess:
    sess.run(tf.global_variables_initializer())

    sf, sw, gf, gw = sess.run(
        [
            spatial_fused,
            spatial_weights,
            global_fused,
            global_weights
        ],
        feed_dict={
            spatial: spatial_data,
            global_features: global_data
        }
    )

    print("Spatial output:", sf.shape)
    print("Spatial weights:", sw.shape)

    print("Global output:", gf.shape)
    print("Global weights:", gw.shape)

    assert sf.shape == (1, 8, 8, 16)
    assert sw.shape == (1, 3, 8, 8, 1)

    assert gf.shape == (1, 16)
    assert gw.shape == (1, 3, 1)

    np.testing.assert_allclose(
        sw.sum(axis=1),
        1.0,
        atol=1e-5
    )

    np.testing.assert_allclose(
        gw.sum(axis=1),
        1.0,
        atol=1e-5
    )

    print("All attention tests passed!")
