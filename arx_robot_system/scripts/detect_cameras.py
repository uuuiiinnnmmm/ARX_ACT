#!/usr/bin/env python3
"""
Detect Intel RealSense cameras and print their serial numbers.
"""
import pyrealsense2 as rs

def detect_cameras():
    print("Detecting Intel RealSense cameras...")
    
    # Create a context object. This object owns the handles to all connected devices
    pipeline = rs.pipeline()
    config = rs.config()
    
    # Get a list of connected devices
    ctx = rs.context()
    devices = ctx.query_devices()
    
    if len(devices) == 0:
        print("No RealSense cameras found!")
        return
    
    print(f"Found {len(devices)} RealSense camera(s):")
    print("=" * 60)
    
    for i, device in enumerate(devices):
        print(f"Camera {i}:")
        print(f"  Name: {device.get_info(rs.camera_info.name)}")
        print(f"  Serial Number: {device.get_info(rs.camera_info.serial_number)}")
        print(f"  Firmware Version: {device.get_info(rs.camera_info.firmware_version)}")
        print(f"  USB Type: {device.get_info(rs.camera_info.usb_type_descriptor)}")
        print("-" * 60)
    
    # Try to start each camera to verify functionality
    print("\nVerifying camera functionality...")
    for i, device in enumerate(devices):
        serial = device.get_info(rs.camera_info.serial_number)
        print(f"Testing camera with serial: {serial}")
        
        try:
            # Configure to use this specific device
            config.enable_device(serial)
            config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
            
            # Start streaming
            pipeline.start(config)
            print(f"  ✓ Camera {serial} started successfully")
            
            # Stop streaming
            pipeline.stop()
        except Exception as e:
            print(f"  ✗ Failed to start camera {serial}: {e}")
        
        # Reset config for next camera
        config = rs.config()
    
    print("\nDetection complete!")

if __name__ == "__main__":
    detect_cameras()
