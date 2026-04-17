"""
RealSense camera test script.
Shows live feed from all connected cameras, prints FPS and resolution.

Usage:
    python3 test_cameras.py
"""
import numpy as np
import cv2
import time
import pyrealsense2 as rs

from arx_constants import CAMERA_NAMES, CAMERA_SERIAL_NUMBERS, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS


def test_cameras():
    # 1. Enumerate all connected devices
    ctx = rs.context()
    devices = ctx.query_devices()
    print(f"Found {len(devices)} RealSense device(s):\n")
    for i, dev in enumerate(devices):
        sn = dev.get_info(rs.camera_info.serial_number)
        name = dev.get_info(rs.camera_info.name)
        fw = dev.get_info(rs.camera_info.firmware_version)
        usb = dev.get_info(rs.camera_info.usb_type_descriptor)
        # Check if this serial is assigned in constants
        role = [k for k, v in CAMERA_SERIAL_NUMBERS.items() if v == sn]
        role_str = role[0] if role else "UNASSIGNED"
        print(f"  [{i}] {name}  Serial: {sn}  FW: {fw}  USB: {usb}  Role: {role_str}")
    print()

    if len(devices) == 0:
        print("No RealSense cameras found!")
        return

    # 2. Start all configured cameras
    pipelines = {}
    for cam_name in CAMERA_NAMES:
        serial = CAMERA_SERIAL_NUMBERS.get(cam_name)
        if not serial:
            print(f"  {cam_name}: No serial number configured, skipping")
            continue

        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.color, CAMERA_WIDTH, CAMERA_HEIGHT, rs.format.rgb8, CAMERA_FPS)

        pipeline = rs.pipeline()
        try:
            profile = pipeline.start(config)
            sensor = profile.get_device().first_color_sensor()
            # Print actual stream info
            stream_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
            print(f"  {cam_name} (serial {serial}): "
                  f"{stream_profile.width()}x{stream_profile.height()}@{stream_profile.fps()}fps  OK")
            pipelines[cam_name] = pipeline
        except Exception as e:
            print(f"  {cam_name} (serial {serial}): FAILED - {e}")

    if not pipelines:
        print("\nNo cameras started successfully!")
        return

    # 3. Live preview with FPS counter
    print(f"\nShowing live feed from {len(pipelines)} camera(s). Press 'q' to quit.\n")

    frame_counts = {name: 0 for name in pipelines}
    fps_values = {name: 0.0 for name in pipelines}
    last_fps_time = time.time()

    try:
        while True:
            images = {}
            for cam_name, pipeline in pipelines.items():
                try:
                    frames = pipeline.wait_for_frames(timeout_ms=100)
                    color_frame = frames.get_color_frame()
                    if color_frame:
                        img = np.asanyarray(color_frame.get_data())
                        images[cam_name] = img
                        frame_counts[cam_name] += 1
                except Exception:
                    pass

            # Calculate FPS every second
            now = time.time()
            if now - last_fps_time >= 1.0:
                dt = now - last_fps_time
                for name in pipelines:
                    fps_values[name] = frame_counts[name] / dt
                    frame_counts[name] = 0
                last_fps_time = now

            # Display each camera
            for cam_name, img in images.items():
                display = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                h, w = display.shape[:2]

                # Overlay info
                fps = fps_values[cam_name]
                serial = CAMERA_SERIAL_NUMBERS[cam_name]
                info = f"{cam_name} | {w}x{h} | {fps:.1f} FPS | SN:{serial}"
                cv2.putText(display, info, (10, 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)

                # Show pixel value at center (sanity check)
                cx, cy = w // 2, h // 2
                pixel = img[cy, cx]
                cv2.putText(display, f"Center RGB: {pixel}", (10, h - 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                cv2.circle(display, (cx, cy), 3, (0, 0, 255), -1)

                cv2.imshow(cam_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        for pipeline in pipelines.values():
            pipeline.stop()

    # 4. Summary
    print("\nTest complete.")
    for cam_name in pipelines:
        print(f"  {cam_name}: Last FPS = {fps_values[cam_name]:.1f}")


if __name__ == '__main__':
    test_cameras()
