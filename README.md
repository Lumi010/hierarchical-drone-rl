# Hierarchical reinforcement learning for drone navigation

I built this quadcopter simulator for my independent final-year project in Computer Systems Engineering at MUET Jamshoro. I wanted to see when a learned policy could steer through a narrow opening in crosswinds. A PPO policy selects waypoints and a PID controller handles the lower-level motion in PyBullet.

[Watch both replays and read the results](https://lumi010.github.io/research/drone-navigation/)

![Goal-guided and sensor-guided PPO flights through the same opening](flight-comparison.jpg)

In this pair of simulated flights the goal-guided policy made contact after 1.36 seconds. The sensor-guided policy reached the goal after 23.49 seconds. These are individual examples. The linked study compares outcomes over multiple courses.

## Code layout

- `env/` contains the simulation environments.
- `control/` handles low-level control.
- `train/` contains the training and evaluation scripts.
- `models/` contains saved policies.

## Running the environments

You can evaluate the trained model in any scenario using the command line:

```bash
conda activate drone_fyp

# Run the Slalom scenario
python train/test_ppo.py --scenario slalom

# Run the Procedural Forest scenario
python train/test_ppo.py --scenario forest

# Run the Drone Racing scenario
python train/test_ppo.py --scenario racing

# Run the Dynamic Tracking scenario
python train/test_ppo.py --scenario tracking

# Run a random mixed evaluation
python train/test_ppo.py --scenario mixed
```

## Training a New Model

To retrain the PPO model from scratch across all environments:

```bash
python train/train_ppo.py --scenario mixed --timesteps 2000000
```

## Requirements
- `gym`
- `stable-baselines3`
- `pybullet`
- `numpy`

