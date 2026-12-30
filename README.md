# Stretch 4 Compliant Gripper

This repository provides tools and utilities for modeling, calibrating, and controlling the standard compliant gripper on the Stretch 4 robot. It includes capabilities for kinematic modeling of the fingertips, teleoperation, and visually estimating fingertip configurations via the wrist-mounted gripper camera.

## Table of Contents
1. [Installation](#installation)
2. [Calibrate the Kinematic Model](#calibrate-the-kinematic-model)
3. [Visualizing Fingertips](#visualizing-fingertips)
4. [Estimating Fingertip Loads](#estimating-fingertip-loads)
5. [Teleoperation](#teleoperation)
6. [Synergy with Grasping Demo](#synergy-with-grasping-demo)

---

## Installation

This repository has been structured as a pip-installable Python package. Collecting gripper calibration data, fitting the calibrated gripper kinematic model, and running teleoperation scripts can be done with or without a remote desktop connection.

For integration with `stretch4_grasping_demo`, you should install this repository on **both** the Stretch 4 robot's onboard NUC computer (Ubuntu 24.04) and your offboard desktop machine (Ubuntu 24.04) running the GPU-accelerated code.

### Prerequisites
Both machines must be running Ubuntu 24.04 and have Python 3.10+ installed. Ensure you have the `stretch_body` ecosystem installed and configured, particularly `HELLO_FLEET_PATH` and `HELLO_FLEET_ID` environment variables. 

### Other Dependencies

Install the following dependencies in the virtual environment associated with this package:

- [`stretch4_flying_gripper`](https://github.com/hello-robot/stretch4_flying_gripper):
  ```bash
  pip install hello-robot-stretch4-flying-gripper
  ```

### Installation Steps

1. Clone the repository to your machine:
   ```bash
   git clone https://github.com/hello-robot/stretch4_compliant_gripper
   cd stretch4_compliant_gripper
   ```

2. Activate the appropriate Python virtual environment:
   - **On the desktop:** You should install this into the existing `stretch4_grasping_demo` virtual environment:
     ```bash
     source ~/repos/stretch4_grasping_demo/.venv/bin/activate
     ```
   - **On the robot:** If you are using a virtual environment for your Stretch software, activate it. Otherwise, if creating a new one:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. Install the package in editable mode:
   ```bash
   pip install -e .
   ```
   *(Note: This automatically installs all required dependencies like `numpy`, `opencv-python`, `scipy`, `pyyaml`, and `pyzmq`.)*

   This installs the `stretch4_compliant_gripper` Python package and the following commands, whose sources are in [stretch4_compliant_gripper/tools/](stretch4_compliant_gripper/tools/):

   | Command | Runs on | Purpose |
   |---|---|---|
   | `stretch_send_gripper_images_and_joint_states` | robot | Stream gripper camera images and synchronized joint states |
   | `stretch_send_gripper_images_joint_states_and_imu` | robot | As above, plus high-rate IMU telemetry |
   | `stretch_send_gripper_and_head_images_with_joint_states` | robot | Stream wrist and head camera images with joint states |
   | `stretch_recv_and_execute_gripper_commands` | robot | Execute gripper commands received over ZMQ |
   | `stretch_recv_gripper_images_and_joint_states` | robot or desktop | Display the gripper image stream |
   | `stretch_recv_gripper_images_joint_states_and_imu` | robot or desktop | Display the gripper image and IMU streams |
   | `stretch_recv_gripper_and_head_images_with_joint_states` | robot or desktop | Display the wrist and head image stream |
   | `stretch_recv_and_detect_fingertips` | robot or desktop | Detect and draw the fingertips on the gripper image stream |
   | `stretch_send_gripper_commands` | robot or desktop | Send gamepad gripper commands over ZMQ |
   | `REx_calibrate_gripper_model` | robot | Run every calibration step for the fitted gripper |
   | `stretch_capture_gripper_data` | robot | Exercise the gripper and record calibration data |
   | `stretch_fit_fingertip_model` | robot | Fit the fingertip kinematic model to calibration data |
   | `stretch_fit_mirror_transforms` | robot | Fit the transforms that predict one fingertip from the other |
   | `stretch_visualize_fingertip_model` | robot or desktop | Show the fitted kinematic model in ReRun |
   | `stretch_create_model_video` | robot or desktop | Render the model over the calibration images |
   | `stretch_create_calibration_video` | robot or desktop | Render the visual fingertip estimates used for calibration |
   | `stretch_sync_calibration_models` | desktop | Copy the calibration files from the robot |
   | `stretch_generate_minimal_urdf` | any | Extract a minimal URDF containing given links |
   | `stretch_visualize_fingertip_depth_range` | robot or desktop | Highlight pixels within the fingertips' swept volume |
   | `stretch_estimate_fingertip_loads` | robot or desktop | Visualize fingertip loads from model vs. visual estimates |
   | `stretch_demo_imu_bump_sound` | robot or desktop | Play a sound when the gripper IMU detects a bump |

   Run any command with `--help` to see its options.

### Network Configuration

By default, every command talks over `127.0.0.1`, so senders and receivers run on the same machine. A command that sends data opens a port and waits for receivers to connect to it; a command that receives data connects to the sender's machine. To use a remote machine connected to the robot:

| Option | Meaning |
|---|---|
| `-r`, `--remote` | For commands that send (`stretch_send_*`): listen on all network interfaces so a remote computer can connect, instead of only on `127.0.0.1`. |
| `--robot_ip IP` | For commands that connect to the robot (`stretch_recv_*` image receivers, `stretch_estimate_fingertip_loads`, `stretch_visualize_fingertip_depth_range`, `stretch_demo_imu_bump_sound`): IP address of the robot, instead of `127.0.0.1`. |
| `--remote_computer_ip IP` | For `stretch_recv_and_execute_gripper_commands`, which connects to the gamepad sender: IP address of the remote computer, instead of `127.0.0.1`. |
| `--images_port`, `--telemetry_port`, `--cmd_port` | Ports for the image/joint state stream (default 4409), fast IMU telemetry (default 4410), and gripper commands (default 4407). Use the same values on both machines. |
| `--network_debug` | Print the active network interfaces at startup. |

For example, with the robot at `100.90.83.97`:

```bash
# On the robot
stretch_send_gripper_images_and_joint_states --remote

# On the desktop
stretch_recv_gripper_images_and_joint_states --robot_ip 100.90.83.97
```

If the connection fails, make sure the ports are not blocked by a firewall, e.g. `sudo ufw allow 4409/tcp`.


## Calibrate the Kinematic Model

Because the flexible fingers on the gripper deform non-linearly, this repository utilizes a data-driven approach to fit a 3D kinematic B-Spline model.

Prior to calibrating, the robot needs to be homed. You can home the robot by running the following command in a terminal:

```bash
stretch_robot_home
```

### 1. Run the Calibration
On the robot, run:
```bash
REx_calibrate_gripper_model
```
This runs every calibration step in turn:

1. Starts streaming high-resolution gripper camera images and synchronized joint states.
2. Straightens the wrist and exercises the gripper through its full range of motion, recording the joint states and the ArUco visual estimates of the fingertips. Keep the gripper clear while it moves.
3. Stops the stream.
4. Fits the fingertip kinematic model to the data.
5. Fits the mirror transforms that predict each fingertip from the other.
6. Renders videos for inspecting the results.

Everything is saved in a timestamped `gripper_calibration_<timestamp>` directory (`calib_dir`) in the current directory, and the model and mirror transforms are also copied to `latest_model_planar.yaml` and `latest_mirror_transforms.yaml` in your robot's `$HELLO_FLEET_PATH/$HELLO_FLEET_ID/calibration_gripper/` directory.

**Optional Arguments:**
- `--output_dir DIR`: Save the calibration in `DIR` instead.
- `--resolution N`: Vertical resolution of the captured gripper camera images (default: 800).
- `--skip_videos`: Do not render the inspection videos. They are also skipped if `ffmpeg` is not installed.

Calibration supports every gripper the robot can have fitted, and reads which one is fitted, and its range of motion, from `stretch4_body`:

| Gripper | Position the model uses | Range |
|---|---|---|
| Stretch Gripper (SG4) V1, servo ID 23 | `pos_pct` | -100 to 300 |
| Stretch Gripper (SG4) V2, servo ID 26 | `pos_pct` | -100 to ~1056 |
| Parallel Jaw Gripper (PJG/PG4) | `pos_mm` | 0 to 76.5 |

The calibration data and the fitted model record the gripper they were calibrated with, and a model can only be used with that gripper: recalibrate after changing grippers. Models calibrated before this was recorded are treated as SG4 V1 models, so they cannot be used on a robot with an SG4 V2. Scripts that use a model with the robot refuse to run, with a `GripperModelMismatchError`, if the robot has a different gripper. They check against the robot params on the computer they run on, and against the gripper that the `stretch_send_*` commands report with every message. Tools that only inspect a model (`stretch_visualize_fingertip_model`, `stretch_create_model_video`, `stretch_fit_mirror_transforms`) do not check.

### 2. Inspect the Results
At this point, it is a good idea to visually inspect the results of the kinematic calibration.

First, watch the model video, `model_planar_<timestamp>_video_<fps>fps.mp4` in `calib_dir`. It overlays the kinematic model estimates onto the gripper images that were used for calibration. The rendered suction cups in blue should closely match the appearance of the actual suction cups in the images.

Second, use ReRun to visualize the 3D kinematic model via the following command. The visualization shows the camera's frame of reference, the plane in which the fingers move, and the suction cup fingertips with their frames of reference.

```bash
stretch_visualize_fingertip_model
```

If the calibration results do not appear to be accurate, watch the calibration video, `calibration_video_<fps>fps.mp4` in `calib_dir`. It visualizes the visually-estimated fingertip frames of reference used for calibration. If the suction cups in this video do not appear to be correctly positioned, you should re-run the calibration procedure. For example, poor lighting can result in poor fingertip estimation based on the ArUco markers, leading to a poor kinematic model.

### 3. Sync to a Desktop
To use these calibration files on your offboard desktop, simply run the provided sync tool on your **desktop**:

```bash
stretch_sync_calibration_models --robot_ip <robot_ip>
```

This tool connects to the robot at the given IP address, downloads the calibration files in a single `scp` command (minimizing password prompts), and extracts the correct `HELLO_FLEET_ID` directly from the downloaded data. It then automatically organizes the models into your desktop's local `~/stretch_user/<robot_id>/calibration_gripper` directory, keeping both machines in sync. It also copies the robot's camera calibration (`calibration_rgb_head_camera.yaml`, the intrinsics of the head and gripper cameras) into `~/stretch_user/<robot_id>/calibration_cameras`. `stretch_send_gripper_and_head_images_with_joint_states` also sends this calibration with every message under `camera_calibration`, so receivers have it without syncing.

### Running the Steps Individually
`REx_calibrate_gripper_model` runs the following commands, which you can also run yourself, for example to refit a model to data you already captured.

1. **Data collection.** Send high-resolution images and synchronized joint states, then, in a separate terminal, run the data collection, which generates a timestamped `calib_dir` containing the raw YAML data:
   ```bash
   stretch_send_gripper_images_and_joint_states --resolution 800
   ```
   ```bash
   stretch_capture_gripper_data
   ```

2. **Fit the kinematic model** to the data that you just collected:
   ```bash
   stretch_fit_fingertip_model <calib_dir>
   ```
   *Motivation:* This script uses robust RANSAC to fit a generic plane to the fingertip trajectories, then uses univariate splines to smoothly map the actuator's kinematic state (i.e., `pos_pct`) to kinematic predictions of the fingertips' frames of reference. It saves the model in `calib_dir` and copies it to `latest_model_planar.yaml` in your robot's `$HELLO_FLEET_PATH/$HELLO_FLEET_ID/calibration_gripper/` directory.

3. **Fit the mirror transforms.** To robustly predict one fingertip from the other (in case one is occluded), estimate mirror transforms that predict the right fingertip's frame from the left's and vice versa:
   ```bash
   stretch_fit_mirror_transforms [<model_path>]
   ```
   *Motivation:* This computes the SE(3) mirror symmetries of the gripper mechanism. It saves them next to the model and copies them to `latest_mirror_transforms.yaml` in the fleet calibration directory. Without a model path, it uses `latest_model_planar.yaml`.

4. **Render the inspection videos** in `calib_dir`:
   ```bash
   stretch_create_model_video [<model_path>]
   stretch_create_calibration_video <calib_dir>
   ```

---

## Visualizing Fingertips

To see the real-time visual estimates of the fingertips and the rendered suction cups overlaid on the camera feed, you can use the following scripts.

1. **`stretch_recv_and_detect_fingertips`**:
   This script receives live images from the robot, runs the ArUco marker detection, and draws the visually-estimated fingertip frames of reference on the images.

2. **`stretch_visualize_fingertip_depth_range`**:
   This script can visualize the visually-estimated fingertip frames, the kinematically-estimated fingertip frames, and the swept volume of the fingertips associated with closing the gripper. While running this visualization, move an object into the gripper as though the gripper were about to grasp it. The pixels on the object's surface that fall within the swept volume of the fingertips should be highlighted in the video.

---

## Estimating Fingertip Loads

In one terminal, the following command should be run:

```bash
stretch_send_gripper_images_and_joint_states
```

Then in another terminal, the user can run one of the following commands:

```bash
stretch_estimate_fingertip_loads
```

or:

```bash
stretch_estimate_fingertip_loads --mode cross_hud
```

Both of these commands visualize how the kinematically predicted fingertip poses differ from the visually estimated fingertip poses. Because the fingers are compliant, these differences correspond with the loads applied to the gripper fingers. Running the script without any command line arguments visualizes differences related to the applied grip force. Running the script with `--mode cross_hud` visualizes quantities associated with other types of loads applied to the finger tips, such as when the gripper makes contact with horizontal or vertical surfaces. 

---

## Teleoperation

You can teleoperate the robot's gripper using an Xbox-style gamepad connected to your remote desktop. This relies on the control logic provided by the `hello-robot-stretch4-flying-gripper` package.

### Local Teleoperation

1. In **Terminal 1** (on the robot):
   Start the command receiver to listen for incoming UDP/ZMQ joint targets:
   ```bash
   stretch_recv_and_execute_gripper_commands
   ```

2. In **Terminal 2** (on the robot):
   Run the gamepad mapping script to broadcast your controller inputs:
   ```bash
   stretch_send_gripper_commands
   ```

### Remote Teleoperation

1. On the **Robot**:
   Start the command receiver to listen for incoming UDP/ZMQ joint targets:
   ```bash
   stretch_recv_and_execute_gripper_commands --remote_computer_ip <desktop_ip>
   ```

2. On the **Desktop**:
   Run the gamepad mapping script to broadcast your controller inputs:
   ```bash
   stretch_send_gripper_commands --remote
   ```
   *Motivation:* This enables you to test that the desktop can control the gripper with acceptable latency and fidelity.

---

## Synergy with Grasping Demo

This repository is designed to run in conjunction with code in the `stretch4_grasping_demo` repository. The grasping demo relies on the network streams and calibration models generated here. The two repositories are packaged in such a way that you can execute a full remote grasping pipeline by running the following commands across three terminal windows.

**ON YOUR DESKTOP MACHINE**
*(With the `stretch4_compliant_gripper` package installed)*

```bash
stretch_sync_calibration_models --robot_ip <robot_ip>
```

**ON THE ROBOT: TERMINAL #1**
*(Starts listening for gripper commands)*
```bash
stretch_recv_and_execute_gripper_commands --remote_computer_ip <desktop_ip>
```

**ON THE ROBOT: TERMINAL #2**
*(Starts broadcasting the camera feed and joint telemetry)*
```bash
stretch_send_gripper_images_and_joint_states --remote
```

**ON THE DESKTOP IN THE stretch4_grasping_demo REPOSITORY**
*(Sync the latest calibration models from the robot first!)*
```bash
# On your desktop:
stretch_sync_calibration_models --robot_ip <robot_ip>

# Then, activate your grasping demo environment:
source ~/repos/stretch4_grasping_demo/.venv/bin/activate
stretch_grasping_demo --model ~/stretch_user/stretch-se4-4010/calibration_gripper/latest_model_planar.yaml --grasp_estimator ellipsoid_2d --robot_ip <robot_ip> OBJECT_DESCRIPTION
```
*(Note: Adjust the model path to match your specific `HELLO_FLEET_ID` as synced).*
