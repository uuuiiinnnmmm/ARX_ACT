#!/usr/bin/env python3
# 直接运行此脚本查看Intel RealSense相机序列号
import pyrealsense2 as rs

ctx = rs.context()
devices = ctx.query_devices()

print("Connected RealSense cameras:")
print("=" * 60)

for i, device in enumerate(devices):
    print(f"Camera {i}:")
    print(f"  Serial: {device.get_info(rs.camera_info.serial_number)}")
    print(f"  Name: {device.get_info(rs.camera_info.name)}")
    print("-" * 60)

if not devices:
    print("No RealSense cameras found!")
