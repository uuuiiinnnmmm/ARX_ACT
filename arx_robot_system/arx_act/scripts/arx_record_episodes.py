"""
ARX X5 Master-Slave data collection script for ACT training.
Inspired by ARX_PLAY's data collection approach.

Usage:
    # Record a single episode
    python3 arx_record_episodes.py --task_name arx_x5_task --episode_idx 0

    # Auto-record multiple episodes (episode_idx=-1)
    python3 arx_record_episodes.py --task_name arx_x5_task --episode_idx -1

Workflow:
    1. Master arm (can0) enters gravity compensation mode
    2. Slave arm (can1) follows master's joint positions in real time
    3. Press 's' to start recording
    4. Auto-stop when max timesteps reached, or press 'q' to stop
    5. Data saved to HDF5 with optional JPEG compression
"""
import os
import sys
import time
import argparse
import functools
import numpy as np
import cv2
import h5py
import threading
from collections import deque

# Force all print() to flush immediately, so Python output is not delayed
# behind C++ SDK messages (which bypass Python's stdout buffer).
print = functools.partial(print, flush=True)

# Add ARX X5 SDK to path and ensure shared libraries are loadable.
# If LD_LIBRARY_PATH is not set, set it and re-exec this script.
arx_sdk_path = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'arx_x5', 'python', 'py', 'arx_x5_python'))
_bimanual_api = os.path.join(arx_sdk_path, 'bimanual', 'api')
_required_ld_paths = [
    os.path.join(_bimanual_api, 'arx_x5_src'),
    _bimanual_api,
    '/opt/ros/humble/lib',
    '/usr/local/lib',
]
_current_ld = os.environ.get('LD_LIBRARY_PATH', '')
_missing = [p for p in _required_ld_paths if p not in _current_ld]
if _missing:
    os.environ['LD_LIBRARY_PATH'] = ':'.join(_required_ld_paths) + (':' + _current_ld if _current_ld else '')
    os.execv(sys.executable, [sys.executable] + sys.argv)

# 添加 arx_x5_python 目录到 Python 路径
sys.path.insert(0, arx_sdk_path)
# 添加 scripts 目录的父目录到 Python 路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import pyrealsense2 as rs

from config.arx_constants import (
    DT, STATE_DIM, NUM_JOINTS,
    MASTER_CAN_PORT, SLAVE_CAN_PORT, ARM_TYPE,
    CAMERA_NAMES, CAMERA_SERIAL_NUMBERS, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS,
    GRIPPER_CLOSE_THRESHOLD, GRIPPER_OPEN_THRESHOLD, GRIPPER_MAX,
    IDLE_VELOCITY_THRESHOLD, IDLE_POSITION_THRESHOLD,
    JPEG_QUALITY,
    TASK_CONFIGS,
    DEFAULT_MAX_TIMESTEPS, DEFAULT_NUM_EPISODES,
    UI_FONT, UI_FONT_SCALE, UI_FONT_THICKNESS, UI_TEXT_COLOR, UI_TEXT_POSITION,
)


class CameraRecorder:
    """Threaded RealSense camera capture with deque buffering.
    Each camera runs in its own thread to avoid sequential blocking."""

    def __init__(self, camera_names, serial_numbers, width=640, height=480, fps=30):
        self.camera_names = camera_names
        self.pipelines = {}
        self.image_deques = {}
        self.running = False

        for name in camera_names:
            serial = serial_numbers[name]
            config = rs.config()
            config.enable_device(serial)
            config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)

            pipeline = rs.pipeline()
            try:
                pipeline.start(config)
            except Exception as e:
                raise RuntimeError(f"Cannot start RealSense camera '{name}' (serial {serial}): {e}")

            self.pipelines[name] = pipeline
            self.image_deques[name] = deque(maxlen=2000)
            print(f"  Camera '{name}' started (serial: {serial}, {width}x{height}@{fps}fps)")

    def start(self):
        self.running = True
        self._threads = []
        for name in self.camera_names:
            t = threading.Thread(target=self._capture_one, args=(name,), daemon=True)
            t.start()
            self._threads.append(t)

    def _capture_one(self, name):
        """Capture loop for a single camera."""
        pipeline = self.pipelines[name]
        dq = self.image_deques[name]
        consecutive_errors = 0
        while self.running:
            try:
                frames = pipeline.wait_for_frames(timeout_ms=100)
                color_frame = frames.get_color_frame()
                if color_frame:
                    image = np.array(color_frame.get_data())
                    dq.append(image)
                    consecutive_errors = 0
            except Exception as e:
                consecutive_errors += 1
                if consecutive_errors % 100 == 1:
                    print(f"  Warning: Camera '{name}' frame error (count={consecutive_errors}): {e}")

    def get_images(self):
        """Get latest image from each camera."""
        result = {}
        for name in self.camera_names:
            dq = self.image_deques[name]
            if len(dq) > 0:
                result[name] = dq[-1].copy()
            else:
                result[name] = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
        return result

    def stop(self):
        self.running = False
        time.sleep(0.1)
        for pipeline in self.pipelines.values():
            try:
                pipeline.stop()
            except Exception:
                pass


def get_arm_state(arm):
    """Get joint positions (6) + gripper (1) = 7-dim state vector."""
    all_pos = list(arm.get_joint_positions())
    joint_pos = all_pos[:NUM_JOINTS]
    gripper_pos = all_pos[NUM_JOINTS] if len(all_pos) > NUM_JOINTS else 0.0
    return np.array(joint_pos + [gripper_pos], dtype=np.float64)


def get_arm_velocities(arm):
    """Get joint velocities (6) + gripper vel (1) = 7-dim velocity vector."""
    all_vel = list(arm.get_joint_velocities())
    joint_vel = all_vel[:NUM_JOINTS]
    gripper_vel = all_vel[NUM_JOINTS] if len(all_vel) > NUM_JOINTS else 0.0
    return np.array(joint_vel + [gripper_vel], dtype=np.float64)


def get_arm_efforts(arm):
    """Get joint currents/efforts (6) + gripper (1) = 7-dim effort vector."""
    all_cur = list(arm.get_joint_currents())
    joint_cur = all_cur[:NUM_JOINTS]
    gripper_cur = all_cur[NUM_JOINTS] if len(all_cur) > NUM_JOINTS else 0.0
    return np.array(joint_cur + [gripper_cur], dtype=np.float64)


def get_arm_eef(arm):
    """Get end-effector pose [x,y,z,w,qx,qy,qz] = 7-dim."""
    eef = list(arm.get_ee_pose())
    return np.array(eef[:7], dtype=np.float64)


def set_arm_action(slave_arm, master_state):
    """Command slave arm to follow master state."""
    slave_arm.set_joint_positions(list(master_state[:NUM_JOINTS]))
    slave_arm.set_catch_pos(float(master_state[NUM_JOINTS]))


def compress_image_jpeg(image, quality=JPEG_QUALITY):
    """Compress RGB image to JPEG bytes."""
    # cv2.imencode expects BGR
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, encoded = cv2.imencode('.jpg', bgr, encode_param)
    return encoded.tobytes()


def create_multi_camera_display(images, camera_names, text=None):
    """Create a display with all camera images side by side."""
    if not camera_names:
        return None

    # Convert all images to BGR
    bgr_images = []
    for name in camera_names:
        if name in images:
            bgr = cv2.cvtColor(images[name], cv2.COLOR_RGB2BGR)
            bgr_images.append(bgr)
        else:
            # Create black placeholder if image not available
            h, w = CAMERA_HEIGHT, CAMERA_WIDTH
            bgr = np.zeros((h, w, 3), dtype=np.uint8)
            bgr_images.append(bgr)

    # Create combined display
    if len(bgr_images) == 1:
        display = bgr_images[0]
    else:
        max_height = max(img.shape[0] for img in bgr_images)

        # Resize images to same height if needed
        resized_images = []
        for img in bgr_images:
            if img.shape[0] != max_height:
                ratio = max_height / img.shape[0]
                new_width = int(img.shape[1] * ratio)
                resized = cv2.resize(img, (new_width, max_height))
                resized_images.append(resized)
            else:
                resized_images.append(img)

        display = np.hstack(resized_images)

    # Add text if provided
    if text:
        cv2.putText(display, text, UI_TEXT_POSITION,
                   UI_FONT, UI_FONT_SCALE, UI_TEXT_COLOR, UI_FONT_THICKNESS)

    return display


def wait_for_init(arm, timeout=10.0):
    """Wait for arm to be idle (all velocities below threshold)."""
    print("Waiting for arm initialization (velocities to settle)...")
    start = time.time()
    while time.time() - start < timeout:
        vel = get_arm_velocities(arm)
        if np.all(np.abs(vel[:NUM_JOINTS]) < IDLE_VELOCITY_THRESHOLD):
            print("  Arm initialized (velocities settled).")
            return True
        time.sleep(0.05)
    print("  Warning: Init timeout, proceeding anyway.")
    return False


def wait_for_gripper_ready(master_arm, slave_arm):
    """
    Two-stage gripper readiness detection (ARX_PLAY style)
    WITH master-slave following active during wait.
      Stage 1: Gripper opens (value > GRIPPER_OPEN_THRESHOLD)
      Stage 2: Gripper closes (value < GRIPPER_CLOSE_THRESHOLD)
    """
    ready_flag = 0
    print("Gripper readiness check (slave is following master):")
    print("  Step 1: Open the master gripper...")

    while ready_flag < 2:
        master_state = get_arm_state(master_arm)
        gripper_val = master_state[NUM_JOINTS]

        # Slave follows master continuously during wait
        set_arm_action(slave_arm, master_state)

        if ready_flag == 0:
            # Stage 1: Wait for gripper to open
            if gripper_val > GRIPPER_OPEN_THRESHOLD and gripper_val < GRIPPER_MAX:
                ready_flag = 1
                print("  Step 2: Now close the master gripper to start recording...")
        elif ready_flag == 1:
            # Stage 2: Wait for gripper to close
            if gripper_val < GRIPPER_CLOSE_THRESHOLD:
                ready_flag = 2
                print("  Ready! Recording will start.")

        time.sleep(DT)

    return True


def check_return_to_idle(slave_arm):
    """Check if arm has returned to idle position (all positions near zero)."""
    state = get_arm_state(slave_arm)
    return np.all(np.abs(state[:NUM_JOINTS]) < IDLE_POSITION_THRESHOLD)


def save_data_thread(dataset_path, timestep_data, camera_names, compress_images):
    """Save episode data to HDF5 in a background thread."""
    try:
        actual_len = len(timestep_data)
        print(f"  Saving {actual_len} timesteps to {dataset_path} ...")

        with h5py.File(dataset_path, 'w', rdcc_nbytes=1024**2 * 2) as root:
            root.attrs['sim'] = False
            root.attrs['compress'] = compress_images

            obs = root.create_group('observations')
            obs.create_dataset('qpos', (actual_len, STATE_DIM), dtype='float64')
            obs.create_dataset('qvel', (actual_len, STATE_DIM), dtype='float64')
            obs.create_dataset('effort', (actual_len, STATE_DIM), dtype='float64')
            obs.create_dataset('eef', (actual_len, 7), dtype='float64')

            image_grp = obs.create_group('images')
            root.create_dataset('action', (actual_len, STATE_DIM), dtype='float64')

            if compress_images:
                # First pass: compress all images to find max size for padding
                all_compressed = {cam: [] for cam in camera_names}
                max_compressed_size = 0
                for data in timestep_data:
                    for cam_name in camera_names:
                        compressed = compress_image_jpeg(data['images'][cam_name])
                        all_compressed[cam_name].append(compressed)
                        max_compressed_size = max(max_compressed_size, len(compressed))

                # Create padded datasets
                for cam_name in camera_names:
                    image_grp.create_dataset(cam_name, (actual_len, max_compressed_size), dtype='uint8')

                # Write compressed data with padding
                for i in range(actual_len):
                    obs['qpos'][i] = timestep_data[i]['qpos']
                    obs['qvel'][i] = timestep_data[i]['qvel']
                    obs['effort'][i] = timestep_data[i]['effort']
                    obs['eef'][i] = timestep_data[i]['eef']
                    root['action'][i] = timestep_data[i]['action']
                    for cam_name in camera_names:
                        compressed = all_compressed[cam_name][i]
                        padded = np.zeros(max_compressed_size, dtype=np.uint8)
                        padded[:len(compressed)] = np.frombuffer(compressed, dtype=np.uint8)
                        image_grp[cam_name][i] = padded
            else:
                # Uncompressed: store raw images
                for cam_name in camera_names:
                    image_grp.create_dataset(
                        cam_name, (actual_len, CAMERA_HEIGHT, CAMERA_WIDTH, 3),
                        dtype='uint8', chunks=(1, CAMERA_HEIGHT, CAMERA_WIDTH, 3))

                for i, data in enumerate(timestep_data):
                    obs['qpos'][i] = data['qpos']
                    obs['qvel'][i] = data['qvel']
                    obs['effort'][i] = data['effort']
                    obs['eef'][i] = data['eef']
                    root['action'][i] = data['action']
                    for cam_name in camera_names:
                        image_grp[cam_name][i] = data['images'][cam_name]

        print(f"  Saved: {dataset_path} ({actual_len} timesteps)")
    except Exception as e:
        print(f"ERROR: Failed to save data: {e}")
        import traceback
        traceback.print_exc()


def record_episodes(task_name, start_episode, num_episodes, max_timesteps, compress_images=False):
    """
    Record one or more episodes of master-slave teleoperation.
    Hardware (arms + cameras) is initialized ONCE and reused across all episodes.

    Controls:
      - 's' to start recording an episode
      - 'q' to stop current recording, save, and proceed to next episode
      - 'e' to exit (quit all remaining episodes)
    """
    from arx_robot_system.arx_x5.python.py.arx_x5_python.bimanual.script import SingleArm

    task_config = TASK_CONFIGS[task_name]
    dataset_dir = task_config['dataset_dir']
    camera_names = task_config['camera_names']

    os.makedirs(dataset_dir, exist_ok=True)

    # ── Initialize hardware ONCE ──
    print("Initializing master arm (gravity compensation)...")
    master_config = {"can_port": MASTER_CAN_PORT, "type": ARM_TYPE, "num_joints": 7, "dt": DT}
    master_arm = SingleArm(master_config)

    print("Initializing slave arm (position control)...")
    slave_config = {"can_port": SLAVE_CAN_PORT, "type": ARM_TYPE, "num_joints": 7, "dt": DT}
    slave_arm = SingleArm(slave_config)

    print("Initializing RealSense cameras...")
    camera_recorder = CameraRecorder(camera_names, CAMERA_SERIAL_NUMBERS,
                                      CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS)
    camera_recorder.start()

    print("Moving slave arm to home position...")
    slave_arm.go_home()
    time.sleep(2.0)
    wait_for_init(slave_arm)

    print("Enabling gravity compensation on master arm...")
    master_arm.gravity_compensation()
    time.sleep(0.5)

    recorded = 0

    try:
        for ep_offset in range(num_episodes):
            ep_idx = start_episode + ep_offset

            print(f"\n{'='*50}")
            print(f"Episode {ep_idx}  ({recorded}/{num_episodes} done)")
            print(f"{'='*50}")

            # ── Follow phase: slave follows master, wait for 's' or 'e' ──
            # Flush stale key events (e.g. 'q' from previous recording stop)
            for _ in range(5):
                cv2.waitKey(1)

            print("Slave is following master. Press 's' to START recording, 'e' to EXIT.")
            user_quit = False
            while True:
                master_state = get_arm_state(master_arm)
                set_arm_action(slave_arm, master_state)

                images = camera_recorder.get_images()
                if camera_names:
                    status_text = f"EP {ep_idx} | Follow | 's'=record  'e'=exit"
                    display = create_multi_camera_display(images, camera_names, status_text)
                    if display is not None:
                        cv2.imshow('ARX X5 Teleop', display)

                key = cv2.waitKey(int(DT * 1000)) & 0xFF
                if key == ord('s'):
                    break
                elif key == ord('e'):
                    user_quit = True
                    break

            if user_quit:
                print("User requested exit.")
                break

            # ── Recording phase ──
            print("\n>>> Recording STARTED! Press 'q' to stop this episode.")
            timestep_data = []
            loop_times = []
            t = 0

            try:
                while t < max_timesteps:
                    loop_start = time.time()

                    master_state = get_arm_state(master_arm)
                    action = master_state.copy()
                    set_arm_action(slave_arm, master_state)

                    slave_qpos = get_arm_state(slave_arm)
                    slave_qvel = get_arm_velocities(slave_arm)
                    slave_effort = get_arm_efforts(slave_arm)
                    slave_eef = get_arm_eef(slave_arm)
                    images = camera_recorder.get_images()

                    timestep_data.append({
                        'qpos': slave_qpos,
                        'qvel': slave_qvel,
                        'effort': slave_effort,
                        'eef': slave_eef,
                        'action': action,
                        'images': images,
                    })
                    t += 1

                    if camera_names:
                        display = create_multi_camera_display(
                            images, camera_names, f"EP {ep_idx} | REC {t}/{max_timesteps}")
                        if display is not None:
                            cv2.imshow('ARX X5 Teleop', display)

                    elapsed = time.time() - loop_start
                    remaining_time = DT - elapsed
                    if remaining_time > 0:
                        key = cv2.waitKey(int(remaining_time * 1000)) & 0xFF
                    else:
                        key = cv2.waitKey(1) & 0xFF

                    if key == ord('q'):
                        print(f"\n>>> Manual stop at step {t}")
                        break

                    if t % 100 == 0:
                        print(f"  Recording... step {t}/{max_timesteps}")

                    loop_times.append(time.time() - loop_start)

            except KeyboardInterrupt:
                print("\nInterrupted by user.")

            # ── Save episode ──
            print(f"DEBUG: timestep_data length = {len(timestep_data)}")
            if not timestep_data:
                print("No data recorded, skipping this episode.")
                continue

            actual_len = len(timestep_data)
            print(f"DEBUG: Actual length = {actual_len}")
            if loop_times:
                mean_dt = np.mean(loop_times)
                actual_hz = 1.0 / mean_dt if mean_dt > 0 else 0
                print(f"\nFrequency: target={1/DT:.0f}Hz, actual={actual_hz:.1f}Hz, "
                      f"mean_dt={mean_dt*1000:.1f}ms, steps={actual_len}")

            dataset_path = os.path.join(dataset_dir, f'episode_{ep_idx}.hdf5')
            if os.path.exists(dataset_path):
                print(f"  Warning: overwriting existing file {dataset_path}")
            try:
                save_thread = threading.Thread(
                    target=save_data_thread,
                    args=(dataset_path, timestep_data, camera_names, compress_images),
                    daemon=False
                )
                save_thread.start()
                print(f"DEBUG: Save thread started")
            except Exception as e:
                print(f"ERROR: Failed to start save thread: {e}")

            # Move slave to home while data saves with slow speed
            print("Moving slave arm to home position...")
            # Set slow speed for homing
            slave_arm.arm.arx_x(200, 800, 5)
            slave_arm.go_home()
            time.sleep(3.0)  # Give more time for slow homing
            # Restore normal speed
            slave_arm.arm.arx_x(500, 2000, 10)

            # Re-enter gravity compensation for next episode
            master_arm.gravity_compensation()
            time.sleep(0.3)

            save_thread.join()
            recorded += 1

    except KeyboardInterrupt:
        print("\nInterrupted by user (Ctrl+C).")

    finally:
        # Cleanup: home + protect + stop cameras
        print("\nCleaning up...")
        # Set slow speed for homing
        slave_arm.arm.arx_x(200, 800, 5)
        slave_arm.go_home()
        time.sleep(3.0)  # Give more time for slow homing
        # Restore normal speed
        slave_arm.arm.arx_x(500, 2000, 10)
        master_arm.protect_mode()
        cv2.destroyAllWindows()
        camera_recorder.stop()

    return recorded


def main():
    parser = argparse.ArgumentParser(description='ARX X5 Master-Slave Data Collection')
    parser.add_argument('--task_name', type=str, required=True, help='Task name from TASK_CONFIGS')
    parser.add_argument('--episode_idx', type=int, default=-1,
                        help='Starting episode index (-1 for auto from 0)')
    parser.add_argument('--max_timesteps', type=int, default=DEFAULT_MAX_TIMESTEPS, help='Max timesteps per episode')
    parser.add_argument('--num_episodes', type=int, default=DEFAULT_NUM_EPISODES, help='Number of episodes to record')
    parser.add_argument('--compress', action='store_true', help='Enable JPEG image compression')
    args = parser.parse_args()

    start_ep = args.episode_idx if args.episode_idx >= 0 else 1
    num_ep = args.num_episodes

    print(f"Task: {args.task_name}, episodes: {start_ep}..{start_ep + num_ep - 1}, "
          f"max_timesteps: {args.max_timesteps}")

    recorded = record_episodes(
        args.task_name, start_ep, num_ep, args.max_timesteps,
        compress_images=args.compress,
    )
    print(f"\nDone! Recorded {recorded} episode(s).")


if __name__ == '__main__':
    main()
