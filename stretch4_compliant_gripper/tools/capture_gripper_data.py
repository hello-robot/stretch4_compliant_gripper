#!/usr/bin/env python3

import os
import time
import zmq
import yaml
import numpy as np
import cv2
import argparse
import stretch4_body.robot.robot_client as rc
from stretch4_compliant_gripper import network_utils as nu
from stretch4_compliant_gripper import telemetry_utils as tu
from stretch4_compliant_gripper import gripper_utils as gu
from stretch4_compliant_gripper.fingertip_detector import FingertipDetector, add_fingertip_detector_args, process_fingertip_detector_args

def format_se3(se3_obj):
    """Convert an SE3 numpy matrix or dictionary (including nested ones) to a list of lists for YAML formatting."""
    if isinstance(se3_obj, np.ndarray):
        return se3_obj.tolist()
    elif isinstance(se3_obj, dict):
        return {k: format_se3(v) for k, v in se3_obj.items()}
    elif isinstance(se3_obj, (list, tuple)):
        return [format_se3(item) for item in se3_obj]
    elif np.isscalar(se3_obj) and hasattr(se3_obj, 'item'):
        return se3_obj.item()
    return se3_obj

def main():
    parser = argparse.ArgumentParser(description='Collect synchronized gripper and camera data.')
    add_fingertip_detector_args(parser)
    parser.add_argument('--images_port', type=int, default=nu.DEFAULT_IMAGES_PORT,
                        help=f'Port for gripper images and joint states (default: {nu.DEFAULT_IMAGES_PORT}).')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Directory to save the calibration data in (default: gripper_calibration_<timestamp> '
                             'in the current directory).')
    args = parser.parse_args()

    # Initialize the robot
    print("Connecting to robot...")
    robot = rc.RobotClient()
    robot.startup()
    if not robot.is_homed():
        import sys
        print("Error: The robot is not homed. Home it with stretch_robot_home, then try again.")
        robot.stop()
        sys.exit(1)

    # Find which gripper is fitted and its range of motion. The calibration sweeps
    # the gripper's full range in the units it reports its position in: pos_pct for
    # the stretch gripper (SG4 V1: -100 to 300, SG4 V2: -100 to ~1056) and pos_mm
    # for the parallel jaw gripper (PJG).
    robot.pull_status()
    gripper_joint = gu.detect_gripper_joint(robot.end_of_arm.status)
    if gripper_joint is None:
        import sys
        print(f"Error: No supported gripper found on the robot. Supported grippers: {gu.GRIPPER_JOINTS}")
        robot.stop()
        sys.exit(1)
    gripper_info = gu.get_gripper_info(gripper_joint)
    pos_key = gripper_info['position_key']
    pos_units = gripper_info['position_units']
    pos_closed, pos_open = gripper_info['position_range']
    pos_span = pos_open - pos_closed
    # move_to()/move_by() take command units (pct for SG4, meters for PJG)
    command_to_position = gu.command_to_position_scale(gripper_joint)
    print(f"Calibrating gripper '{gripper_joint}' (tool: {gripper_info.get('tool')}, "
          f"servo ID: {gripper_info.get('servo_id')}), {pos_key} range: "
          f"{pos_closed:.2f} to {pos_open:.2f} {pos_units}")

    # Initialize FingertipDetector
    print("Initializing Fingertip Detector...")
    detector = process_fingertip_detector_args(args)

    # Setup ZMQ subscriber for gripper images
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.SUBSCRIBE, b'')
    # We want the newest image to be read
    socket.setsockopt(zmq.CONFLATE, 1)

    # Use local gripper and joints port
    address = nu.connect_address(False, None, args.images_port)
    print(f"Connecting ZMQ Subscriber to {address}")
    socket.connect(address)
    
    # Wait for the first message to guarantee the stream is active
    print("Waiting for camera stream... (Ensure stretch_send_gripper_images_and_joint_states is running)")
    try:
        # Use blocking recv
        first_msg = socket.recv_pyobj()
        print("Camera stream active! First image received.")
    except Exception as e:
        import sys
        print(f"Error connecting to camera stream: {e}")
        robot.stop()
        sys.exit(1)

    # The joint states sent with the images must report this gripper's position
    first_js = first_msg.get('closest_joint_state') if isinstance(first_msg, dict) else None
    if first_js is not None and gu.gripper_position(first_js.get('gripper'), pos_key) is None:
        import sys
        print(f"Error: The camera stream's joint states do not report '{pos_key}' for the {gripper_joint}. "
              f"Restart the sender with the latest version of stretch_send_gripper_images_and_joint_states.")
        robot.stop()
        sys.exit(1)

    # Creating directories
    current_time_str = time.strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or f"gripper_calibration_{current_time_str}"
    closing_dir = os.path.join(output_dir, "closing_images")
    opening_dir = os.path.join(output_dir, "opening_images")
    os.makedirs(closing_dir, exist_ok=True)
    os.makedirs(opening_dir, exist_ok=True)
    print(f"Created calibration directory: {output_dir}")

    # Motion parameters, as fractions of the gripper's full span so they suit
    # every gripper. For SG4 V1 (a 400 pct span) these are a 1 pct step, a 10 pct
    # end-of-travel tolerance, and 20 pct without an image before aborting.
    loop_sleep_time = 0.001
    step_size = pos_span * (1.0 / 400.0)
    pos_epsilon = pos_span * (10.0 / 400.0)
    lost_stream_travel = pos_span * (20.0 / 400.0)
    # If the gripper stops short of its limit (e.g. a contact guard holds it),
    # end the sweep once it has made no progress for this long
    stall_progress = pos_span * 0.005
    stall_timeout_s = 3.0

    camera_matrix = np.array([
        [425.0, 0.0, 320.0],
        [0.0, 425.0, 240.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)
    distortion_coefficients = np.zeros(5, dtype=np.float64)
    rgb_camera_info = {
        'camera_matrix': camera_matrix,
        'distortion_coefficients': distortion_coefficients
    }

    # Helper function to move and collect
    def collect_data(motion_direction):
        fully_done = False
        jsh = tu.JointStateHistory(maxlen=100000, warn_on_discontinuity=False)
        images_data = []

        motion_verb = "close" if motion_direction == 'closing' else "open"
        print(f"\nCommanding gripper to {motion_verb}...")
        start_time = time.time()

        robot.pull_status()
        raw_gripper_status = robot.end_of_arm.status[gripper_joint]
        last_image_pos = raw_gripper_status[pos_key]
        last_progress_pos = last_image_pos
        last_progress_time = time.time()
        step_command = step_size / command_to_position

        while not fully_done:
            # Command movement
            if motion_direction == 'closing':
                robot.end_of_arm.move_by(gripper_joint, -step_command)
            else:
                robot.end_of_arm.move_by(gripper_joint, step_command)
                
            robot.push_command()
            robot.pull_status()
            raw_gripper_status = robot.end_of_arm.status[gripper_joint]
            current_pos = raw_gripper_status[pos_key]
            
            # Try to grab an image (NOBLOCK)
            try:
                output_dict = socket.recv_pyobj(flags=zmq.NOBLOCK)
                
                if 'joint_state_history' in output_dict:
                    jsh.add_states(output_dict['joint_state_history'])
                
                # Dynamically pull factory calibration if available
                if 'camera_matrix' in output_dict and 'distortion_coefficients' in output_dict:
                    rgb_camera_info['camera_matrix'] = output_dict['camera_matrix']
                    rgb_camera_info['distortion_coefficients'] = output_dict['distortion_coefficients']

                if 'color_image_compressed' in output_dict:
                    color_image = cv2.imdecode(np.frombuffer(output_dict['color_image_compressed'], np.uint8), cv2.IMREAD_COLOR)
                else:
                    color_image = output_dict['color_image']
                sys_timestamp = output_dict['system_timestamp']
                img_num = output_dict['image_number']
                
                rgb_camera_info['image_resolution'] = [color_image.shape[1], color_image.shape[0]]
                
                # Update tracking variable since we got an image!
                last_image_pos = current_pos

                # Use the synced closest position for detector input, or fallback to polled
                closest_js = output_dict.get('closest_joint_state')
                sync_pos = gu.gripper_position(closest_js.get('gripper'), pos_key) if closest_js else None
                if sync_pos is None:
                    sync_pos = current_pos

                fingertips = detector.process_image(color_image, rgb_camera_info, pos_pct=sync_pos)
                if 'left' in fingertips and 'right' in fingertips:
                    images_data.append({
                        'left_frame': format_se3(fingertips['left']),
                        'right_frame': format_se3(fingertips['right']),
                        'fingertips_raw': fingertips,
                        'image': color_image,
                        'image_timestamp': sys_timestamp,
                        'image_number': img_num
                    })
            except zmq.Again:
                if abs(current_pos - last_image_pos) > lost_stream_travel:
                    import sys
                    error_msg = f"\nERROR: Camera image stream connection lost. " \
                                f"Gripper traversed >5% of its range (from {last_image_pos:.1f} to {current_pos:.1f} {pos_units}) without receiving a single image. " \
                                f"\nAborting calibration."
                    print(error_msg)
                    robot.stop()
                    sys.exit(1)

            # Check if fully done
            if motion_direction == 'closing':
                if current_pos <= pos_closed + pos_epsilon:
                    fully_done = True
            else:
                if current_pos >= pos_open - pos_epsilon:
                    fully_done = True

            # Check if the gripper has stalled short of its limit
            if abs(current_pos - last_progress_pos) > stall_progress:
                last_progress_pos = current_pos
                last_progress_time = time.time()
            elif not fully_done and time.time() - last_progress_time > stall_timeout_s:
                print(f"Warning: Gripper stopped {motion_direction} at {current_pos:.2f} {pos_units}, "
                      f"short of its limit. Ending this sweep.")
                fully_done = True

            time.sleep(loop_sleep_time)

        print(f"Motion completed. Synchronizing and annotating {len(images_data)} captured images...")
        
        # Get all assembled joint states
        all_joint_states = jsh.get_history_list()

        # Synchronize data and annotate
        synchronized_data = []
        for img_entry in images_data:
            img_ts = img_entry['image_timestamp']
            
            # Note: the joint states sent over ZMQ store their PC timestamp in 'timestamp_pc' within the 'gripper' dict
            # Wait, no, the root dict has 'timestamp_pc'. Let's verify. RobotStatePoller adds `timestamp_pc = gripper_st.get('timestamp_pc', 0.0)` ... wait.
            # No, RobotStatePoller has data = {'gripper': {...}, ...}. Does it add 'timestamp_pc' to the root dict?
            # It uses `state['timestamp'] = time.time()` and `state['monotonic_timestamp'] = time.monotonic()`
            
            # Find closest before
            before_candidates = [s for s in all_joint_states if s.get('timestamp') is not None and s['timestamp'] <= img_ts]
            # Find closest after
            after_candidates = [s for s in all_joint_states if s.get('timestamp') is not None and s['timestamp'] > img_ts]
            
            if before_candidates and after_candidates:
                closest_before_state = max(before_candidates, key=lambda s: s['timestamp'])
                closest_after_state = min(after_candidates, key=lambda s: s['timestamp'])
                
                # fit_fingertip_model.py reads the gripper position from gripper_status_before/after,
                # under the position key named in the metadata ('pos_pct' for SG4, 'pos_mm' for PJG)
                pos_before = gu.gripper_position(closest_before_state.get('gripper'), pos_key)
                pos_after = gu.gripper_position(closest_after_state.get('gripper'), pos_key)
                if pos_before is None or pos_after is None:
                    continue
                img_entry['gripper_status_before'] = {pos_key: pos_before}
                img_entry['gripper_status_after'] = {pos_key: pos_after}
                
                # Remove objects that should not be serialized
                img_entry.pop('fingertips_raw')
                color_image = img_entry.pop('image')
                
                # Save Raw Image
                target_dir = closing_dir if motion_direction == 'closing' else opening_dir
                raw_filename = f"raw_image_{img_entry['image_number']:05d}.png"
                img_entry['image_filename'] = raw_filename
                
                raw_path = os.path.join(target_dir, raw_filename)
                cv2.imwrite(raw_path, color_image)
                
                synchronized_data.append(img_entry)

        return synchronized_data


    # First: orient the wrist and fully open the gripper without capturing (prep)
    print("Orienting wrist and fully opening the gripper (preparation)...")
    robot.end_of_arm.move_to('wrist_yaw', 0.0)
    robot.end_of_arm.move_to('wrist_pitch', 0.0)
    robot.end_of_arm.move_to('wrist_roll', 0.0)
    robot.end_of_arm.move_to(gripper_joint, pos_open / command_to_position)
    robot.push_command()
    time.sleep(3)

    # Now capture data while closing
    closing_data = collect_data('closing')

    # Now capture data while opening
    opening_data = collect_data('opening')

    robot.stop()

    print(f"Captured {len(closing_data)} valid synchronous frames during closing.")
    print(f"Captured {len(opening_data)} valid synchronous frames during opening.")

    # Save to yaml files
    robot_id = os.environ.get('HELLO_FLEET_ID', 'unknown_robot')
    
    metadata = {
        'robot_id': robot_id,
        'capture_time': current_time_str,
        'gripper': gripper_info,
        'image_resolution': rgb_camera_info.get('image_resolution', [640, 400]),
        'camera_matrix': rgb_camera_info['camera_matrix'].tolist() if isinstance(rgb_camera_info['camera_matrix'], np.ndarray) else rgb_camera_info['camera_matrix'],
        'distortion_coefficients': rgb_camera_info['distortion_coefficients'].tolist() if isinstance(rgb_camera_info['distortion_coefficients'], np.ndarray) else rgb_camera_info['distortion_coefficients']
    }
    
    closing_output = {
        'metadata': metadata,
        'data': closing_data
    }
    opening_output = {
        'metadata': metadata,
        'data': opening_data
    }

    closing_filename = os.path.join(output_dir, f'closing_gripper_data_{current_time_str}.yaml')
    opening_filename = os.path.join(output_dir, f'opening_gripper_data_{current_time_str}.yaml')

    with open(closing_filename, 'w') as f:
        yaml.dump(closing_output, f, sort_keys=False)
    print(f"\nSaved {closing_filename}")

    with open(opening_filename, 'w') as f:
        yaml.dump(opening_output, f, sort_keys=False)
    print(f"Saved {opening_filename}")

if __name__ == '__main__':
    main()
