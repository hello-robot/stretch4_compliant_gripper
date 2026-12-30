#!/usr/bin/env python3
"""
Calibrate the fingertip kinematic model of the gripper fitted to this robot, running
every step in turn:

  1. Start streaming gripper images and joint states (send_gripper_images_and_joint_states).
  2. Exercise the gripper through its range while recording calibration data (capture_gripper_data).
  3. Stop the stream.
  4. Fit the fingertip kinematic model (fit_fingertip_model).
  5. Fit the mirror transforms between the fingertips (fit_mirror_transforms).
  6. Render videos for inspecting the results (create_model_video, create_calibration_video).

Run it on the robot, after homing it. The model and mirror transforms are saved in
the calibration directory and copied to $HELLO_FLEET_PATH/$HELLO_FLEET_ID/calibration_gripper/.
"""
import argparse
import glob
import os
import shutil
import signal
import subprocess
import sys
import time

import zmq

from stretch4_compliant_gripper import network_utils as nu

TOOLS = 'stretch4_compliant_gripper.tools.'


class StepFailed(Exception):
    pass


def banner(step, total, title):
    print(f"\n{'=' * 70}\n[{step}/{total}] {title}\n{'=' * 70}", flush=True)


def run_tool(module, *tool_args):
    """Runs one of the package's tools in a subprocess, raising StepFailed if it fails."""
    command = [sys.executable, '-m', TOOLS + module, *[str(a) for a in tool_args]]
    result = subprocess.run(command)
    if result.returncode != 0:
        raise StepFailed(f"{module} exited with code {result.returncode}.")


def tail(path, lines=20):
    try:
        with open(path, 'r', errors='replace') as f:
            return ''.join(f.readlines()[-lines:])
    except OSError:
        return ''


def start_sender(resolution, images_port, log_path):
    """Starts the gripper image and joint state stream in the background, logging to log_path."""
    command = [sys.executable, '-m', TOOLS + 'send_gripper_images_and_joint_states',
               '--resolution', str(resolution), '--images_port', str(images_port)]
    log = open(log_path, 'w')
    # In its own session, so a Ctrl-C at the terminal reaches it only through stop_sender()
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    process.log = log
    return process


def wait_for_stream(sender, images_port, log_path, timeout_s):
    """Waits until the sender publishes its first message, raising StepFailed if it exits or times out."""
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.SUBSCRIBE, b'')
    socket.setsockopt(zmq.CONFLATE, 1)
    socket.connect(nu.connect_address(False, None, images_port))
    try:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if socket.poll(500):
                socket.recv()
                return
            if sender.poll() is not None:
                raise StepFailed(
                    f"The gripper image stream exited (code {sender.returncode}) before sending an image. "
                    f"Is another sender already using port {images_port}?\n"
                    f"Last lines of {log_path}:\n{tail(log_path)}")
        raise StepFailed(f"No images from the gripper image stream after {timeout_s:.0f} s.\n"
                         f"Last lines of {log_path}:\n{tail(log_path)}")
    finally:
        socket.close(linger=0)
        context.term()


def stop_sender(sender):
    """Stops the stream as Ctrl-C would, so it releases the camera, escalating if it does not exit."""
    if sender.poll() is None:
        for sig, wait_s in ((signal.SIGINT, 15), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
            try:
                os.killpg(sender.pid, sig)
            except ProcessLookupError:
                break
            try:
                sender.wait(timeout=wait_s)
                break
            except subprocess.TimeoutExpired:
                continue
    sender.log.close()


def newest(pattern):
    paths = glob.glob(pattern)
    return max(paths, key=os.path.getmtime) if paths else None


def main():
    parser = argparse.ArgumentParser(
        prog='REx_calibrate_gripper_model',
        description='Calibrate the fingertip kinematic model of the gripper fitted to this robot: stream the '
                    'gripper camera, capture calibration data, fit the model and mirror transforms, and render '
                    'videos for inspecting the results. Home the robot first.')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Directory to save the calibration data, model, and videos in '
                             '(default: gripper_calibration_<timestamp> in the current directory).')
    parser.add_argument('--resolution', type=int, default=800,
                        help='Vertical resolution of the gripper camera images captured (default: 800).')
    parser.add_argument('--images_port', type=int, default=nu.DEFAULT_IMAGES_PORT,
                        help=f'Local port for the gripper image stream (default: {nu.DEFAULT_IMAGES_PORT}).')
    parser.add_argument('--stream_timeout', type=float, default=60.0,
                        help='Seconds to wait for the gripper image stream to start (default: 60).')
    parser.add_argument('--skip_videos', action='store_true',
                        help='Do not render the model and calibration videos.')
    args = parser.parse_args()

    calib_dir = os.path.abspath(args.output_dir or f"gripper_calibration_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(calib_dir, exist_ok=True)

    videos = not args.skip_videos
    if videos and shutil.which('ffmpeg') is None:
        print("Warning: ffmpeg was not found, so the videos will not be rendered.")
        videos = False
    total = 6 if videos else 5

    fleet_path = os.environ.get('HELLO_FLEET_PATH')
    fleet_id = os.environ.get('HELLO_FLEET_ID')
    fleet_dir = os.path.join(fleet_path, fleet_id, 'calibration_gripper') if fleet_path and fleet_id else None
    if fleet_dir is None:
        print("Warning: HELLO_FLEET_PATH or HELLO_FLEET_ID is not set, so the model will only be saved in "
              f"{calib_dir}, not in the fleet calibration directory.")

    print(f"Calibrating the gripper. Saving to: {calib_dir}")
    print("The wrist will straighten and the gripper will open and close fully. Keep the gripper clear.")

    sender = None
    try:
        banner(1, total, 'Starting the gripper image stream')
        sender_log = os.path.join(calib_dir, 'send_gripper_images_and_joint_states.log')
        sender = start_sender(args.resolution, args.images_port, sender_log)
        wait_for_stream(sender, args.images_port, sender_log, args.stream_timeout)
        print(f"Streaming (log: {sender_log}).")

        banner(2, total, 'Capturing calibration data')
        run_tool('capture_gripper_data', '--output_dir', calib_dir, '--images_port', args.images_port)

        banner(3, total, 'Stopping the gripper image stream')
        stop_sender(sender)
        sender = None

        banner(4, total, 'Fitting the fingertip kinematic model')
        run_tool('fit_fingertip_model', calib_dir)
        model_path = newest(os.path.join(calib_dir, 'model_planar_*.yaml'))
        if model_path is None:
            raise StepFailed(f"fit_fingertip_model did not save a model in {calib_dir}.")

        banner(5, total, 'Fitting the mirror transforms')
        run_tool('fit_mirror_transforms', model_path)

        if videos:
            banner(6, total, 'Rendering videos for inspection')
            run_tool('create_model_video', model_path)
            run_tool('create_calibration_video', calib_dir)
    except StepFailed as e:
        print(f"\nCalibration failed: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nCalibration interrupted.")
        sys.exit(130)
    finally:
        if sender is not None:
            print("Stopping the gripper image stream...")
            stop_sender(sender)

    print(f"\n{'=' * 70}\nGripper calibration complete.\n{'=' * 70}")
    print(f"Calibration directory: {calib_dir}")
    print(f"Model:                 {model_path}")
    if fleet_dir:
        for i, name in enumerate(('latest_model_planar.yaml', 'latest_mirror_transforms.yaml')):
            path = os.path.join(fleet_dir, name)
            if os.path.exists(path):
                print(f"{'Fleet copies:' if i == 0 else '':<23}{path}")
    if videos:
        for video in sorted(glob.glob(os.path.join(calib_dir, '*.mp4'))):
            print(f"Video:                 {video}")
    print("\nInspect the results: the suction cups rendered in the model video should match the real ones.")
    print("To view the model in 3D, run: stretch_visualize_fingertip_model")


if __name__ == '__main__':
    main()
