"""
ARX X5 ACT model inference script.

Usage:
    python3 arx_eval.py --ckpt_dir ./ckpt --task_name arx_x5_task --max_timesteps 1000

Loads a trained ACT model and runs it on the slave arm in real time.
"""
import os
import sys
import time
import argparse
import functools
import pickle
import numpy as np
import cv2
import torch
from einops import rearrange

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

_script_dir = os.path.dirname(os.path.abspath(__file__))
# Add project root directory to Python path
sys.path.insert(0, os.path.abspath(os.path.join(_script_dir, '../../..')))
sys.path.insert(0, arx_sdk_path)
sys.path.insert(0, _script_dir)
sys.path.insert(0, os.path.join(_script_dir, '..'))

from arx_robot_system.arx_act.config.arx_constants import (
    DT, STATE_DIM, NUM_JOINTS,
    SLAVE_CAN_PORT, ARM_TYPE,
    CAMERA_SERIAL_NUMBERS, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS,
    TASK_CONFIGS,
)
from arx_record_episodes import CameraRecorder, get_arm_state, create_multi_camera_display
from arx_robot_system.act.core.policy import ACTPolicy


def make_policy(policy_config):
    policy = ACTPolicy(policy_config)
    return policy


def get_image(images, camera_names):
    """Process camera images for model input."""
    curr_images = []
    for cam_name in camera_names:
        img = images[cam_name]  # (H, W, 3) uint8
        img = rearrange(img, 'h w c -> c h w')
        curr_images.append(img)
    curr_image = np.stack(curr_images, axis=0)
    curr_image = torch.from_numpy(curr_image / 255.0).float().cuda().unsqueeze(0)
    return curr_image


def eval_arx(args):
    from arx_robot_system.arx_x5.python.py.arx_x5_python.bimanual import SingleArm

    ckpt_dir = args.ckpt_dir
    task_name = args.task_name
    max_timesteps = args.max_timesteps
    temporal_agg = args.temporal_agg
    task_config = TASK_CONFIGS[task_name]
    camera_names = task_config['camera_names']
    state_dim = task_config.get('state_dim', STATE_DIM)

    # Build policy config (must match training config)
    policy_config = {
        'lr': 1e-5,
        'num_queries': args.chunk_size,
        'kl_weight': args.kl_weight,
        'hidden_dim': args.hidden_dim,
        'dim_feedforward': args.dim_feedforward,
        'lr_backbone': 1e-5,
        'backbone': 'resnet18',
        'enc_layers': 4,
        'dec_layers': 7,
        'nheads': 8,
        'camera_names': camera_names,
        'state_dim': state_dim,
        'policy_class': args.policy_class,
        'seed': args.seed,
        'num_epochs': args.num_epochs,
        'ckpt_dir': ckpt_dir,
        'task_name': task_name,
    }

    # Load policy
    ckpt_path = os.path.join(ckpt_dir, 'policy_epoch_300_seed_0.ckpt')
    policy = make_policy(policy_config)
    loading_status = policy.load_state_dict(torch.load(ckpt_path))
    print(f"Loaded model: {loading_status}")
    policy.cuda()
    policy.eval()

    # Load normalization stats
    stats_path = os.path.join(ckpt_dir, 'dataset_stats.pkl')
    with open(stats_path, 'rb') as f:
        stats = pickle.load(f)

    pre_process = lambda s_qpos: (s_qpos - stats['qpos_mean']) / stats['qpos_std']
    post_process = lambda a: a * stats['action_std'] + stats['action_mean']

    # Initialize hardware
    print("Initializing slave arm...")
    slave_config = {"can_port": SLAVE_CAN_PORT, "type": ARM_TYPE, "num_joints": 7, "dt": DT}
    slave_arm = SingleArm(slave_config)

    print("Initializing RealSense cameras...")
    camera_recorder = CameraRecorder(camera_names, CAMERA_SERIAL_NUMBERS,
                                      CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS)
    camera_recorder.start()

    try:
        # Move to home
        print("Moving slave arm to home position...")
        slave_arm.go_home()
        time.sleep(2.0)

        print("\n" + "=" * 50)
        print("Ready for autonomous execution!")
        print("  Press 's' to START, 'q' to STOP")
        print("=" * 50 + "\n")

        # Wait for start signal
        while True:
            images = camera_recorder.get_images()
            if camera_names:
                display = create_multi_camera_display(images, camera_names, "Press 's' to start")
                if display is not None:
                    cv2.imshow('ARX X5 Eval', display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                break
            elif key == ord('q'):
                return

        # Temporal aggregation setup
        query_frequency = policy_config['num_queries']
        if temporal_agg:
            query_frequency = 1
            num_queries = policy_config['num_queries']
            all_time_actions = torch.zeros([max_timesteps, max_timesteps + num_queries, state_dim]).cuda()
            action_populated = torch.zeros([max_timesteps, max_timesteps + num_queries], dtype=torch.bool).cuda()

        print("Running policy...")

        with torch.inference_mode():
            for t in range(max_timesteps):
                loop_start = time.time()

                # Get observation
                qpos_numpy = get_arm_state(slave_arm)
                images = camera_recorder.get_images()

                # Preprocess
                qpos = pre_process(qpos_numpy)
                qpos = torch.from_numpy(qpos).float().cuda().unsqueeze(0)
                curr_image = get_image(images, camera_names)

                # Query policy
                if t % query_frequency == 0:
                    all_actions = policy(qpos, curr_image)

                if temporal_agg:
                    all_time_actions[[t], t:t + num_queries] = all_actions
                    action_populated[t, t:t + num_queries] = True
                    actions_for_curr_step = all_time_actions[:, t]
                    populated_mask = action_populated[:, t]
                    actions_for_curr_step = actions_for_curr_step[populated_mask]
                    
                    # 限制聚合窗口大小，只考虑最近的5个动作
                    window_size = min(5, len(actions_for_curr_step))
                    recent_actions = actions_for_curr_step[-window_size:]
                    
                    # 增加k值，使历史动作权重衰减更快
                    k = 0.95
                    exp_weights = np.exp(-k * np.arange(window_size))
                    exp_weights = exp_weights / exp_weights.sum()
                    exp_weights = torch.from_numpy(exp_weights).cuda().unsqueeze(dim=1)
                    raw_action = (recent_actions * exp_weights).sum(dim=0, keepdim=True)
                else:
                    raw_action = all_actions[:, t % query_frequency]

                # Post-process action
                raw_action = raw_action.squeeze(0).cpu().numpy()
                action = post_process(raw_action)

                # Execute action on slave arm
                joint_positions = list(action[:NUM_JOINTS])
                gripper_pos = float(action[NUM_JOINTS])

                slave_arm.set_joint_positions(joint_positions)
                slave_arm.set_catch_pos(gripper_pos)

                # Display
                if camera_names:
                    display = create_multi_camera_display(images, camera_names, f"Step {t}/{max_timesteps}")
                    if display is not None:
                        cv2.imshow('ARX X5 Eval', display)

                # Maintain control frequency and handle keyboard input
                elapsed = time.time() - loop_start
                remaining_time = DT - elapsed
                if remaining_time > 0:
                    key = cv2.waitKey(int(remaining_time * 1000)) & 0xFF
                else:
                    key = cv2.waitKey(1) & 0xFF

                if key == ord('q'):
                    print(f"\nStopped at timestep {t}")
                    break

                if t % 100 == 0:
                    print(f"  Step {t}/{max_timesteps}")

    except KeyboardInterrupt:
        print("\nInterrupted by user.")

    finally:
        cv2.destroyAllWindows()
        camera_recorder.stop()
        # Return to home
        print("Moving slave arm to home position...")
        slave_arm.go_home()
        time.sleep(2.0)
        print("Done!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_dir', type=str, required=True, help='Checkpoint directory')
    parser.add_argument('--task_name', type=str, required=True, help='Task name from TASK_CONFIGS')
    parser.add_argument('--max_timesteps', type=int, default=1000, help='Max timesteps for evaluation')
    parser.add_argument('--temporal_agg', action='store_true', help='Enable temporal aggregation')
    parser.add_argument('--chunk_size', type=int, default=100, help='Action chunk size')
    parser.add_argument('--kl_weight', type=float, default=10.0, help='KL weight')
    parser.add_argument('--hidden_dim', type=int, default=512, help='Hidden dimension')
    parser.add_argument('--dim_feedforward', type=int, default=3200, help='Feedforward dimension')
    parser.add_argument('--policy_class', type=str, default='ACT', help='Policy class (ACT or CNNMLP)')
    parser.add_argument('--seed', type=int, default=1, help='Random seed')
    parser.add_argument('--num_epochs', type=int, default=1000, help='Number of training epochs')
    args = parser.parse_args()

    eval_arx(args)
