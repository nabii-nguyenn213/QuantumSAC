# QuantumSAC

## Environments 
| | [Pendulum-v1](https://gymnasium.farama.org/environments/classic_control/pendulum/) | [InvertedPendulum](https://gymnasium.farama.org/environments/mujoco/inverted_pendulum/) | [MountainCarContinuous-v0](https://gymnasium.farama.org/environments/classic_control/mountain_car_continuous/) | [LunarLander-v3](https://gymnasium.farama.org/environments/box2d/lunar_lander/) |
| --- | ---------------- | ------------------ | --------------------------------------- | --------------- |
| Visualization |![](assets/pendulum.gif) | ![](assets/inverted_pendulum.gif) | ![](assets/mountain_car_continuous.gif)| ![](assets/lunar_lander.gif) |
| Action Space | (1, ) | (1, ) | (1, ) | (2, ) |
| Observation Space| (3, ) | (4, ) | (2, ) | (8, ) |

| | [BipedalWalker-v3](https://gymnasium.farama.org/environments/box2d/bipedal_walker/) | [Hopper-v5](https://gymnasium.farama.org/environments/mujoco/hopper/) | [HalfCheetah-v5](https://gymnasium.farama.org/environments/mujoco/half_cheetah/) | [Walker2d-v5](https://gymnasium.farama.org/environments/mujoco/walker2d/) |
| --- | ------ | ---------------- | --------------------------------------- | --------------- |
| Visualization | ![](assets/bipedal_walker.gif) | ![](assets/hopper.gif) | ![](assets/half_cheetah.gif)| ![](assets/walker2d.gif) |
| Action Space | (4, ) | (3, ) | (6, ) | (6, ) |
| Observation Space| (24, ) | (11, ) | (17, ) | (17, ) |

## Results 

<!-- | | Pendulum-v1      | MountainCarContinuous-v0 | LunarLander-v3  | -->
<!-- | --- | ---------------- | --------------------------------------- | --------------- | -->
<!-- |Classsical| ![]() | ![]()| ![]() | -->
<!-- |Quantum Actor| ![]() | ![]()| ![]() | -->
<!-- |Quantum Critic| ![]() | ![]()| ![]() | -->
<!-- |Quantum Actor-Critic| ![]() | ![]()| ![]() | -->
<!---->
<!-- | | Hopper-v5 | HalfCheetah-v5 | Walker2d-v5 | -->
<!-- | --- | ---------------- | --------------------------------------- | --------------- | -->
<!-- |Classical| ![]() | ![]()| ![]() | -->
<!-- |Quantum Actor| ![]() | ![]()| ![]() | -->
<!-- |Quantum Critic| ![]() | ![]()| ![]() | -->
<!-- |Quantum Actor-Critic| ![]() | ![]()| ![]() | -->


## Dependencies & Installation 

- Python version : 3.11.14
- Libraries : 
    - gymnasium==1.2.3
    - matplotlib==3.10.8
    - mpi4py==4.1.1 (optional)
    - numpy==2.4.3
    - omegaconf==2.3.0
    - pandas==3.0.1
    - pennylane==0.44.0
    - PyYAML==6.0.3
    - torch==2.10.0
    - tensorboard==2.20.0
- Installation 
```bash 
pip install -r requirements.txt
```
- If you use [conda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html) virtual environment
```bash 
conda create -n qsac python=3.11.14
conda activate qsac
pip install -r requirements.txt
```
- **Verify Setup**(Optional) : After installing the dependencies, run the following command to verify that the environment is configured correctly:
```bash 
python utils/verify_setup.py
```

## Usage 
### Train
- You can train SAC/QSAC agent by running the following command 
```bash
# Example Usage
python main.py --agent quantum --mode Actor --env LunarLander-v3 --config configs/QSAC.yaml --qpu default.qubit
```
- `--agent` : Training with SAC agent or QSAC agent
    - Values : 
        - `Classical` : SAC agent
        - `Quantum` : QSAC agent
    - Default value : `Classical`
- `--mode` : Select the training mode for QSAC agent
    - Values : 
        - `Actor`: train QSAC with Quantum Actor
        - `Critic`: train QSAC with Quantum Critic 
        - `ActorCritic`: train QSAC with Quantum Actor-Critic (Full QSAC)
    - Default value : `mode` in configuration file. 
- `--env` : Any supported Gymnasium environment 
    - Default value : `env_name` in configuration file. 
- `--config` : Config file path 
    - Default value : `configs/SAC.yaml` or `configs/QSAC.yaml` depends on `--type`
- `--qpu` : quantum device 
    - Values : 
        - `default.qubit`, `lightning.qubit`, `lightning.gpu`
        - Default value : `train.QPU_device` in configuration file. 

- Or train with [MPI](https://docs.open-mpi.org/en/v5.0.x/installing-open-mpi/quickstart.html) : train multiple agents with different seeds in parallel
```bash
# Example Usage
mpirun -n 4 python main.py --agent Quantum --mode Actor
```
- `-n` : the number of processes (MPI ranks) that will run the program

### Description of Configuration Parameters

| Parameter        | Description                             | Example Value   |
| ---------------- | --------------------------------------- | --------------- |
| `reward_scaler`  | Scaling factor applied to rewards.      | `1.0`           |
| `action_lim`     | Maximum action magnitude.               | `1.0`           |
| `memory_size`    | Replay buffer capacity.                 | `200000`        |
| `learning_start` | Steps collected before training starts. | `5000`          |
| `tau`            | Soft target update rate.                | `0.005`         |
| `gamma`          | Reward discount factor.                 | `0.99`          |
| `alpha`          | Entropy coefficient.                    | `0.2`           |
| `auto_entropy`   | Enables automatic entropy tuning.       | `true`          |
| `qnn_layers`     | Number of quantum circuit layers.       | `3`             |
| `qnn_type`       | Quantum network architecture.           | `PoolingVQC`    |
| `pooling_type`   | Quantum pooling strategy.               | `mod_c_partial` |
| `normalize_obs`  | Enables observation normalization.      | `true`          |

### Tensorboard 
- Training results can be visualized using TensorBoard:
```bash
# Exmaple Usage
tensorboard --logdir=logs/tensorboard_logs/Quantum/LunarLander-v3/QSAC_LunarLander_20260323_045445
```
- Or you can using TensorBoard to visualize results during traninig: 
```bash 
./scripts/run_current_tensorboard.sh
```
### Demonstrate
- Visualize trained agent by running the following command 
```bash
```

## Use cpu16-training branch

### If you already cloned the repo 
Go to the project folder 
```bash 
cd QuantumSAC 
```
```bash 
git fetch origin 
git switch -c cpu16-training origin/cpu16-training
git pull
```
### If the branch already exists locally 
```bash 
git switch cpu16-training
git pull
```

### If you have not cloned the repo yet 
```bash 
git clone -b cpu16-training https://github.com/nabii-nguyenn213/QuantumSAC.git
cd QuantumSAC
```
### Check current branch 
```bash 
git branch 
```
Expected output : 
```bash
* cpu16-training
```

### Training 
```bash
python main.py --agent quantum 
```

## Environment Tested 
- [ ] Pendulum-v1 
- [ ] MountainCarContinuous-v0
- [ ] LunarLander-v3 (C) 
- [ ] BipedalWalker-v3
- [ ] Walker2d-v5 
- [ ] HalfCheetah-v5 
- [ ] Hopper-v5 
