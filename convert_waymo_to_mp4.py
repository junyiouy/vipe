#!/usr/bin/env python3

import os
import shutil
import subprocess
from pathlib import Path
import json
from typing import List
import argparse

def sort_images_by_timestamp(image_dir: Path, max_images: int = None) -> List[Path]:
    """Sort images by their timestamp filename and optionally limit count"""
    images = list(image_dir.glob("*.jpg"))
    # Extract timestamp from filename and sort
    images.sort(key=lambda x: int(x.stem))
    
    # Limit number of images if specified
    if max_images is not None:
        images = images[:max_images]
        
    return images

def create_mp4_from_images(image_dir: Path, output_mp4: Path, fps: int = 10, target_size: str = "1920x1280", max_images: int = None):
    """Convert image sequence to MP4 using ffmpeg"""
    
    # Create temporary symlinked directory with sequential naming
    temp_dir = image_dir.parent / f"temp_{image_dir.name}"
    temp_dir.mkdir(exist_ok=True)
    
    try:
        # Sort images by timestamp with optional limit
        sorted_images = sort_images_by_timestamp(image_dir, max_images)
        print(f"Found {len(sorted_images)} images in {image_dir.name} (limited to {max_images if max_images else 'all'})")
        
        # Create sequential symlinks
        for i, img_path in enumerate(sorted_images):
            symlink_path = temp_dir / f"frame_{i:06d}.jpg"
            if symlink_path.exists():
                symlink_path.unlink()
            symlink_path.symlink_to(img_path.resolve())
        
        # Use ffmpeg to create MP4 with unified resolution
        cmd = [
            'ffmpeg', '-y',
            '-framerate', str(fps),
            '-i', str(temp_dir / 'frame_%06d.jpg'),
            '-vf', f'scale={target_size}',  # Scale to target resolution
            '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p',
            '-crf', '18',  # High quality
            str(output_mp4)
        ]
        
        print(f"Creating {output_mp4.name}...")
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            print(f"Error creating {output_mp4}: {result.stderr}")
            return False
        else:
            print(f"Successfully created {output_mp4}")
            return True
            
    finally:
        # Clean up temp directory
        if temp_dir.exists():
            shutil.rmtree(temp_dir)

def convert_waymo_dataset(dataset_dir: Path, output_dir: Path, fps: int = 10, target_size: str = "1920x1280", max_cameras: int = None, max_images: int = None, camera_names: list = None):
    """Convert Waymo dataset to MP4 format for ViPE inference"""
    
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    
    images_dir = dataset_dir / "images"
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    
    transforms_file = dataset_dir / "transforms.json"
    if not transforms_file.exists():
        raise FileNotFoundError(f"transforms.json not found: {transforms_file}")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get camera list from directory
    all_camera_dirs = [d for d in images_dir.iterdir() if d.is_dir()]
    
    # Filter by specific camera names if provided
    if camera_names is not None:
        camera_dirs = [d for d in all_camera_dirs if d.name in camera_names]
        print(f"Filtering to specified cameras: {camera_names}")
    else:
        camera_dirs = all_camera_dirs
        
    # Limit number of cameras if specified
    if max_cameras is not None:
        camera_dirs = camera_dirs[:max_cameras]
        
    actual_camera_names = [d.name for d in camera_dirs]
    all_camera_names = [d.name for d in all_camera_dirs]
    
    print(f"Available cameras: {all_camera_names}")
    print(f"Processing cameras: {actual_camera_names}")
    
    # Convert each camera to MP4
    success_count = 0
    for camera_dir in camera_dirs:
        camera_name = camera_dir.name
        output_mp4 = output_dir / f"{camera_name}.mp4"
        
        if create_mp4_from_images(camera_dir, output_mp4, fps, target_size, max_images):
            success_count += 1
    
    # Filter and copy transforms.json to output directory as sensor_params.json
    output_params = output_dir / "sensor_params.json"
    
    # Load original transforms.json
    with open(transforms_file, 'r') as f:
        original_data = json.load(f)
    
    # Filter sensor_params to only include processed cameras
    filtered_data = original_data.copy()
    if 'sensor_params' in filtered_data:
        # Keep only cameras that were actually processed
        processed_camera_names = [d.name for d in camera_dirs if (output_dir / f'{d.name}.mp4').exists()]
        
        # Filter sensor_params
        filtered_sensor_params = {}
        for key, value in filtered_data['sensor_params'].items():
            if key in processed_camera_names or key == 'camera_order':
                if key == 'camera_order':
                    # Update camera_order to only include processed cameras
                    filtered_sensor_params[key] = [cam for cam in value if cam in processed_camera_names]
                else:
                    filtered_sensor_params[key] = value
        
        filtered_data['sensor_params'] = filtered_sensor_params
    
    # Save filtered sensor parameters
    with open(output_params, 'w') as f:
        json.dump(filtered_data, f, indent=2)
    
    print(f"Saved filtered sensor parameters to {output_params} (cameras: {processed_camera_names})")
    
    print(f"\nConversion completed: {success_count}/{len(camera_dirs)} cameras successful")
    print(f"Output directory: {output_dir}")
    print(f"MP4 videos created for cameras: {[d.name for d in camera_dirs if (output_dir / f'{d.name}.mp4').exists()]}")
    
    return success_count == len(camera_dirs)

def main():
    parser = argparse.ArgumentParser(description="Convert Waymo dataset to MP4 format for ViPE inference")
    parser.add_argument("dataset_dir", help="Path to Waymo dataset directory")
    parser.add_argument("--output_dir", "-o", help="Output directory for MP4 files", default=None)
    parser.add_argument("--fps", type=int, default=10, help="Frame rate for output videos (default: 10)")
    parser.add_argument("--target_size", default="1920x1280", help="Target resolution for all videos (default: 1920x1280)")
    parser.add_argument("--max_cameras", type=int, default=None, help="Maximum number of cameras to process (default: all)")
    parser.add_argument("--max_images", type=int, default=None, help="Maximum number of images per camera (default: all)")
    parser.add_argument("--cameras", nargs='+', default=None, help="Specific camera names to process (e.g., --cameras FRONT FRONT_LEFT)")
    
    args = parser.parse_args()
    
    dataset_dir = Path(args.dataset_dir)
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = dataset_dir.parent / f"{dataset_dir.name}_mp4"
    
    try:
        success = convert_waymo_dataset(dataset_dir, output_dir, args.fps, args.target_size, args.max_cameras, args.max_images, args.cameras)
        if success:
            print(f"\n✅ All conversions successful!")
            print(f"\nTo run ViPE inference:")
            print(f"python run.py pipeline=default streams=custom_multiview_stream \\")
            print(f"  streams.base_path={output_dir} \\")
            print(f"  streams.sensor_params_path={output_dir}/sensor_params.json")
        else:
            print(f"\n❌ Some conversions failed")
            return 1
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())