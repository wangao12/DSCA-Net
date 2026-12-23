# DSCA-Net for Autonomous Trench Navigation

DSCA-Net learns from expert demonstrations to guide a drone autonomously through narrow, winding trenches.

## How it works

A dual-stream cross-attention network (DSCA-Net) combines visual appearance from RGB frames with motion cues from dense optical flow. Local image texture determines how much weight the network gives to motion features. For example, a featureless wall provides few cues for estimating motion, so the network gives its flow features less weight.

The network predicts velocity and yaw-rate commands from a short sequence of frames. A feedback controller converts these commands into motor inputs.

## Experiments

We evaluated DSCA-Net in MuJoCo under 12 simulated conditions, varying course length, curvature, width, starting position, and image intensity. The study includes baseline comparisons, component ablations, and a comparison with direct motor control.
