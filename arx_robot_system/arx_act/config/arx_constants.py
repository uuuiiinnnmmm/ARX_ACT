import numpy as np
import cv2

### ARX X5 Robot Parameters
DT = 0.05  # 20Hz control frequency (matches ARX X5 SDK default dt)
NUM_JOINTS = 6  # 6 revolute joints
STATE_DIM = 7   # 6 joints + 1 gripper

# Joint names (matches x5.urdf)
JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]

# Joint axis definitions (from URDF):
#   joint1: Z-axis (base rotation)
#   joint2: Y-axis (shoulder pitch)
#   joint3: Y-axis (elbow pitch)
#   joint4: Y-axis (forearm pitch)
#   joint5: Z-axis (wrist rotation)
#   joint6: X-axis (wrist pitch)

# URDF joint limits: all joints [-10, 10] rad (software limits, actual mechanical limits are tighter)

# Home joint positions (from go_home(), all zeros = fully upright)
HOME_JOINT_POSITIONS = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

### CAN Port Configuration
MASTER_CAN_PORT = "can1"  # Master arm: gravity compensation, human drags
SLAVE_CAN_PORT = "can0"   # Slave arm: position control, follows master
ARM_TYPE = 0              # 0=x5.urdf (standard), 1=x5_master.urdf, 2=x5_2025.urdf

### Gripper Configuration
# set_catch_pos(pos): positive = open, negative/zero = close
# From test_keyboard.py: steps of ±0.2, typical range [-1, 5]
# From ARX_PLAY: encoder range [0, 5.0]
GRIPPER_OPEN = 5.0    # Max open position (encoder units)
GRIPPER_CLOSE = 0.0   # Fully closed position (encoder units)

# Gripper readiness thresholds (for data collection trigger)
GRIPPER_CLOSE_THRESHOLD = 0.1   # Below this = gripper is closed
GRIPPER_OPEN_THRESHOLD = 1.0    # Above this = gripper is open
GRIPPER_MAX = 5.0               # Max encoder value

### Intel RealSense D435I Camera Configuration
# Two cameras used on this system:
#   cam_high:  Serial 346522074669 (overhead/fixed camera)
#   cam_wrist: Serial 347622073355 (wrist-mounted camera)
# Adjust serial ↔ role mapping based on physical placement:
CAMERA_NAMES = ['cam_high', 'cam_wrist']
CAMERA_SERIAL_NUMBERS = {
    'cam_high':  '346522074669',   # Overhead/fixed camera
    'cam_wrist': '347622073355',   # Wrist-mounted camera
}
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# Legacy OpenCV device IDs (fallback, not recommended for multi-camera)
CAMERA_IDS = [0, 2]

### Auto-stop Thresholds (for data collection)
IDLE_VELOCITY_THRESHOLD = 0.05   # Init wait: all velocities below this
IDLE_POSITION_THRESHOLD = 0.03   # Return-to-idle: all joint positions below this

### JPEG Compression
JPEG_QUALITY = 50  # Quality for --compress mode (0-100)

### Task Configurations
TASK_CONFIGS = {
    'arx_x5_task': {
        'dataset_dir': '/home/ccc/arx_1/data/arx_x5_task',
        'num_episodes': 50,
        'episode_len': 1000,
        'camera_names': ['cam_high', 'cam_wrist'],
        'state_dim': 7,
    },
}

### ACT (Autonomous Capability Transfer) Constants

# Recording Configuration
DEFAULT_TRIGGER_MODE = 'gripper'  # Default trigger mode: gripper, keyboard, or movement
MOVEMENT_DETECTION_THRESHOLD = 0.05  # Joint position threshold for movement detection

# Trigger mode options
TRIGGER_MODES = ['gripper', 'keyboard', 'movement']

# Default recording parameters
DEFAULT_MAX_TIMESTEPS = 1000  # Default max timesteps per episode
DEFAULT_NUM_EPISODES = 50  # Default number of episodes to record

# UI Configuration
UI_FONT = cv2.FONT_HERSHEY_SIMPLEX
UI_FONT_SCALE = 0.6
UI_FONT_THICKNESS = 2
UI_TEXT_COLOR = (0, 0, 255)  # BGR format
UI_TEXT_POSITION = (10, 30)
