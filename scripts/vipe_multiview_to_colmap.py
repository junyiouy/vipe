#!/usr/bin/env python3

import argparse
import logging

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import imageio
import numpy as np
import torch

from scipy.spatial.transform import Rotation

from vipe.slam.interface import SLAMMap
from vipe.utils.cameras import CameraType
from vipe.utils.depth import reliable_depth_mask_range
from vipe.utils.io import (
    ArtifactPath,
    read_depth_artifacts,
    read_intrinsics_artifacts,
    read_pose_artifacts,
    read_rgb_artifacts,
)


# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def quaternion_from_matrix(matrix: np.ndarray) -> np.ndarray:
    """Convert rotation matrix to quaternion (w, x, y, z)."""
    rotation = Rotation.from_matrix(matrix[:3, :3])
    quat_xyzw = rotation.as_quat()  # Returns [x, y, z, w]
    return np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])  # Convert to [w, x, y, z]


def matrix_to_colmap_pose(c2w_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert camera-to-world matrix to COLMAP format.
    COLMAP uses world-to-camera transformation.
    """
    w2c = np.linalg.inv(c2w_matrix)
    quaternion = quaternion_from_matrix(w2c)
    translation = w2c[:3, 3]
    return quaternion, translation


def write_cameras_txt(output_dir: Path, all_intrinsics_data: Dict[int, Tuple[torch.Tensor, int, int]]):
    """
    Write COLMAP cameras.txt file for multiple cameras.
    all_intrinsics_data: {camera_id: (intrinsics_tensor, frame_width, frame_height)}
    """
    cameras_file = output_dir / "cameras.txt"

    with open(cameras_file, "w") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write(f"# Number of cameras: {len(all_intrinsics_data)}\n")

        for cam_id, (intrinsics, frame_width, frame_height) in all_intrinsics_data.items():
            # Assuming PINHOLE camera type for simplicity, extend if other types are needed
            fx, fy, cx, cy = intrinsics.cpu().numpy()
            f.write(f"{cam_id} PINHOLE {frame_width} {frame_height} {fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}\n")

    logger.info(f"Written cameras.txt with {len(all_intrinsics_data)} cameras.")


def write_images_txt(output_dir: Path, all_pose_data: List[Tuple[int, int, np.ndarray, str]]):
    """
    Write COLMAP images.txt file for multiple cameras.
    all_pose_data: List of (camera_id, frame_idx, c2w_matrix, image_filename)
    """
    images_file = output_dir / "images.txt"

    with open(images_file, "w") as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        f.write(f"# Number of images: {len(all_pose_data)}\n")

        for i, (cam_id, frame_idx, pose_matrix, image_filename) in enumerate(all_pose_data):
            # Convert pose to COLMAP format
            quaternion, translation = matrix_to_colmap_pose(pose_matrix)
            qw, qx, qy, qz = quaternion
            tx, ty, tz = translation

            # Write image line
            f.write(f"{i + 1} {qw:.9f} {qx:.9f} {qy:.9f} {qz:.9f} {tx:.9f} {ty:.9f} {tz:.9f} {cam_id} {image_filename}\n")
            # Empty points2D line (no 2D-3D correspondences)
            f.write("\n")

    logger.info(f"Written images.txt with {len(all_pose_data)} images")


def write_points3d_txt_from_slam_maps(output_dir: Path, all_slam_maps: List[SLAMMap]):
    """Write points3D.txt from multiple SLAM maps."""
    points3d_file = output_dir / "points3D.txt"

    # First pass: count total points
    total_points = 0
    for slam_map in all_slam_maps:
        for keyframe_idx in range(len(slam_map.dense_disp_frame_inds)):
            xyz, _ = slam_map.get_dense_disp_pcd(keyframe_idx)
            total_points += len(xyz)

    # Second pass: write the file
    with open(points3d_file, "w") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write(f"# Number of points: {total_points}\n")

        current_point_id = 1

        for slam_map in all_slam_maps:
            for keyframe_idx, frame_idx in enumerate(slam_map.dense_disp_frame_inds):
                xyz, rgb = slam_map.get_dense_disp_pcd(keyframe_idx)
                xyz = xyz.cpu().numpy()
                rgb = rgb.cpu().numpy()

                for pts_xyz, pts_rgb in zip(xyz, rgb):
                    x, y, z = pts_xyz
                    r, g, b = (pts_rgb * 255).astype(np.uint8)
                    # Include TRACK[] information to match COLMAP format
                    # Using frame_idx as image_id and current_point_id as point2d_idx for compatibility
                    f.write(f"{current_point_id} {x:.6f} {y:.6f} {z:.6f} {r} {g} {b} 0.0 {frame_idx} {current_point_id} 0 0 0 0\n")
                    current_point_id += 1

    logger.info(f"Written points3D.txt with {total_points} points from {len(all_slam_maps)} SLAM maps.")


def write_points3d_txt_from_depth_multiview(
    output_dir: Path,
    all_depth_data: List[Tuple[int, List[Tuple[int, torch.Tensor]]]], # List of (cam_id, [(frame_idx, depth_tensor)])
    all_pose_data_for_depth: List[Tuple[int, int, np.ndarray]], # List of (cam_id, frame_idx, c2w_matrix)
    all_intrinsics_data: Dict[int, Tuple[torch.Tensor, int, int]], # {cam_id: (intrinsics_tensor, frame_width, frame_height)}
    depth_step: int,
    spatial_subsample: int = 4,
):
    """Write COLMAP points3D.txt file from multiple depth maps."""
    points3d_file = output_dir / "points3D.txt"
    image_dir = output_dir / "images"
    
    all_points = []
    current_point_id = 1

    # Group pose data by camera ID and frame index for quick lookup
    pose_lookup = defaultdict(dict)
    for cam_id, frame_idx, c2w_matrix in all_pose_data_for_depth:
        pose_lookup[cam_id][frame_idx] = c2w_matrix

    # Group intrinsics by camera ID
    intrinsics_lookup = {cam_id: data[0] for cam_id, data in all_intrinsics_data.items()}
    camera_type = CameraType.PINHOLE # Assuming pinhole for now

    for cam_id, depth_frames in all_depth_data:
        logger.info(f"Processing depth maps for camera {cam_id}")
        
        rays: np.ndarray | None = None
        cam_intrinsics = intrinsics_lookup[cam_id]
        _, frame_width, frame_height = all_intrinsics_data[cam_id] # Get original frame dimensions

        camera_model = camera_type.build_camera_model(cam_intrinsics)
        disp_v, disp_u = torch.meshgrid(
            torch.arange(frame_height).float()[::spatial_subsample],
            torch.arange(frame_width).float()[::spatial_subsample],
            indexing="ij",
        )
        if camera_type == CameraType.PANORAMA:
            disp_v = disp_v / (frame_height - 1)
            disp_u = disp_u / (frame_width - 1)
        disp = torch.ones_like(disp_v)
        pts, _, _ = camera_model.iproj_disp(disp, disp_u, disp_v)
        rays = pts[..., :3].numpy()
        if camera_type != CameraType.PANORAMA:
            rays /= rays[..., 2:3]

        for idx, (frame_idx, depth) in enumerate(depth_frames):
            if idx % 30 == 0:
                logger.info(f"Processed {idx} depth maps for camera {cam_id}")

            if idx % depth_step != 0:
                continue

            # Construct image filename for RGB lookup (assuming it's saved)
            image_filename_pattern = f"cam{cam_id}_frame_{frame_idx:06d}.jpg"
            rgb_path = image_dir / image_filename_pattern
            
            if not rgb_path.exists():
                logger.warning(f"RGB image not found for {image_filename_pattern}, skipping 3D point generation for this frame.")
                continue

            rgb = cv2.cvtColor(cv2.imread(str(rgb_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            rgb = rgb[::spatial_subsample, ::spatial_subsample]

            if depth is not None:
                pcd = rays * depth.numpy()[::spatial_subsample, ::spatial_subsample, None]
                depth_mask = reliable_depth_mask_range(depth)[::spatial_subsample, ::spatial_subsample].numpy()
                rgb, pcd = rgb[depth_mask], pcd[depth_mask]
                
                c2w_matrix = pose_lookup[cam_id].get(frame_idx)
                if c2w_matrix is None:
                    logger.warning(f"Pose not found for camera {cam_id}, frame {frame_idx}, skipping 3D point generation.")
                    continue

                pcd = pcd @ c2w_matrix[:3, :3].T + c2w_matrix[:3, 3][None]

                for pts_rgb, pts_xyz in zip(rgb, pcd):
                    x, y, z = pts_xyz
                    r, g, b = (pts_rgb).astype(np.uint8)
                    # Include TRACK[] information to match COLMAP format
                    # Using frame_idx as image_id and current_point_id as point2d_idx for compatibility
                    all_points.append(f"{current_point_id} {x:.6f} {y:.6f} {z:.6f} {r} {g} {b} 0.0 {frame_idx} {current_point_id} 0 0 0 0\n")
                    current_point_id += 1

    with open(points3d_file, "w") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write(f"# Number of points: {len(all_points)}\n")
        f.writelines(all_points)

    logger.info(f"Written points3D.txt with {len(all_points)} points from multiple depth maps.")


def extract_frames_multiview(all_rgb_artifacts: List[Tuple[int, Path]], output_dir: Path) -> Dict[int, Tuple[int, int]]:
    """
    Extract frames from multiple video paths to individual image files,
    ensuring unique filenames and returning dimensions per camera.
    all_rgb_artifacts: List of (camera_id, rgb_path)
    Returns: {camera_id: (frame_width, frame_height)}
    """
    images_dir = output_dir / "images"
    images_dir.mkdir(exist_ok=True)

    camera_dimensions = {}

    for cam_id, video_path in all_rgb_artifacts:
        logger.info(f"Extracting frames from {video_path} for camera {cam_id}")
        frame_width, frame_height = 0, 0
        for frame_idx, rgb in read_rgb_artifacts(video_path):
            frame_filename = f"cam{cam_id}_frame_{frame_idx:06d}.jpg"
            frame_path = images_dir / frame_filename
            frame_height, frame_width = rgb.shape[:2]
            imageio.imwrite(str(frame_path), (rgb.cpu().numpy() * 255).astype(np.uint8))
            if frame_idx % 30 == 0:
                logger.info(f"Extracted {frame_idx} frames for camera {cam_id}")
        
        camera_dimensions[cam_id] = (frame_width, frame_height)
        logger.info(f"Extracted frames for camera {cam_id} to {images_dir}")

    return camera_dimensions


def convert_vipe_multiview_to_colmap(
    vipe_results_root_path: Path, output_path: Path, depth_step: int, use_slam_map: bool
):
    """Convert ViPE reconstruction results from multiple cameras to a single COLMAP format."""

    logger.info(f"Converting ViPE results from {vipe_results_root_path} to COLMAP format at {output_path}")

    output_path.mkdir(parents=True, exist_ok=True)

    # Discover all unique artifact names (camera names)
    rgb_dir = vipe_results_root_path / "rgb"
    if not rgb_dir.exists():
        raise FileNotFoundError(f"RGB directory not found: {rgb_dir}. Cannot discover camera names.")

    camera_names = sorted(list(set(f.stem for f in rgb_dir.glob("*.mp4"))))
    if not camera_names:
        raise ValueError(f"No RGB video files found in {rgb_dir}. Cannot discover camera names.")

    all_artifacts: List[ArtifactPath] = []
    for cam_name in camera_names:
        all_artifacts.append(ArtifactPath(vipe_results_root_path, cam_name))

    if not all_artifacts:
        raise ValueError("No ViPE artifacts found across all provided paths.")

    # Assign unique camera IDs and collect data
    all_rgb_paths: List[Tuple[int, Path]] = []
    all_pose_data: List[Tuple[int, int, np.ndarray, str]] = [] # (cam_id, frame_idx, c2w_matrix, image_filename)
    all_pose_data_for_depth: List[Tuple[int, int, np.ndarray]] = [] # (cam_id, frame_idx, c2w_matrix)
    all_intrinsics_data: Dict[int, Tuple[torch.Tensor, int, int]] = {} # {cam_id: (intrinsics_tensor, frame_width, frame_height)}
    all_depth_data: List[Tuple[int, List[Tuple[int, torch.Tensor]]]] = [] # List of (cam_id, [(frame_idx, depth_tensor)])
    all_slam_maps: List[SLAMMap] = []

    current_camera_id = 1
    for artifact in all_artifacts:
        logger.info(f"Processing artifact: {artifact.artifact_name} as Camera ID {current_camera_id}")

        # Verify required files exist for each artifact
        required_files = [artifact.rgb_path, artifact.pose_path, artifact.intrinsics_path]
        if not use_slam_map:
            required_files.append(artifact.depth_path)
        for file_path in required_files:
            if not file_path.exists():
                raise FileNotFoundError(f"Required file not found for camera {current_camera_id} ({artifact.artifact_name}): {file_path}")

        # Collect RGB paths for frame extraction
        all_rgb_paths.append((current_camera_id, artifact.rgb_path))

        # Collect intrinsics (assuming constant per camera for now, taking the first frame's)
        _, intrinsics_list, camera_types = read_intrinsics_artifacts(artifact.intrinsics_path, artifact.camera_type_path)
        if camera_types[0] != CameraType.PINHOLE:
            logger.warning(f"Camera {current_camera_id} ({artifact.artifact_name}) is not PINHOLE type. Only PINHOLE is fully supported for now.")
        
        # Placeholder for frame_width, frame_height, will be updated after extract_frames_multiview
        all_intrinsics_data[current_camera_id] = (intrinsics_list[0], 0, 0) 

        # Collect pose data
        pose_data_np = np.load(artifact.pose_path)
        poses_matrices = pose_data_np["data"]  # Shape: (N, 4, 4)
        frame_indices = pose_data_np["inds"]  # Frame indices

        for pose_matrix, frame_idx in zip(poses_matrices, frame_indices):
            image_filename = f"cam{current_camera_id}_frame_{frame_idx:06d}.jpg"
            all_pose_data.append((current_camera_id, frame_idx, pose_matrix, image_filename))
            all_pose_data_for_depth.append((current_camera_id, frame_idx, pose_matrix))

        # Collect depth data
        if not use_slam_map:
            depth_frames_for_cam = []
            for frame_idx, depth_tensor in read_depth_artifacts(artifact.depth_path):
                depth_frames_for_cam.append((frame_idx, depth_tensor))
            all_depth_data.append((current_camera_id, depth_frames_for_cam))

        # Collect SLAM map
        if use_slam_map:
            assert artifact.slam_map_path.exists(), f"SLAM map not found for camera {current_camera_id} ({artifact.artifact_name}), please ensure pipeline.output.save_slam_map=true was set."
            slam_map = SLAMMap.load(artifact.slam_map_path, device=torch.device("cpu"))
            all_slam_maps.append(slam_map)

        current_camera_id += 1

    # Extract frames and get video dimensions for each camera
    camera_dimensions = extract_frames_multiview(all_rgb_paths, output_path)
    # Update intrinsics data with actual frame dimensions
    for cam_id, (intrinsics_tensor, _, _) in all_intrinsics_data.items():
        if cam_id in camera_dimensions:
            width, height = camera_dimensions[cam_id]
            all_intrinsics_data[cam_id] = (intrinsics_tensor, width, height)
        else:
            logger.warning(f"Could not find dimensions for camera {cam_id}, using placeholder 0x0.")
            all_intrinsics_data[cam_id] = (intrinsics_tensor, 0, 0)


    # Write COLMAP files
    write_cameras_txt(output_path, all_intrinsics_data)
    write_images_txt(output_path, all_pose_data)
    if use_slam_map:
        write_points3d_txt_from_slam_maps(output_path, all_slam_maps)
    else:
        write_points3d_txt_from_depth_multiview(output_path, all_depth_data, all_pose_data_for_depth, all_intrinsics_data, depth_step)

    logger.info("COLMAP multi-view conversion completed successfully!")
    logger.info(f"Output directory: {output_path}")
    logger.info("Files created:")
    logger.info("  - cameras.txt: Camera intrinsics for all cameras")
    logger.info("  - images.txt: Camera poses for all images, linked to respective cameras")
    logger.info("  - points3D.txt: Merged 3D points")
    logger.info("  - images/: Individual frame images with unique names (e.g., camX_frame_YYYYYY.jpg)")


def main():
    """Main function for ViPE multi-view to COLMAP conversion script."""
    parser = argparse.ArgumentParser(
        description="Convert ViPE multi-view reconstruction results to a single COLMAP format",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "vipe_results_root_path",
        type=Path,
        help="Path to the root directory of ViPE results (e.g., /path/to/vipe_results/)",
    )
    parser.add_argument("--use_slam_map", action="store_true", help="Use SLAM map to unproject depth maps")
    parser.add_argument("--depth_step", type=int, default=16, help="Step size for depth extraction (default: 16)")
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output directory for COLMAP format (default: <vipe_results_root_path>_multiview_colmap)",
    )

    args = parser.parse_args()

    if not args.vipe_results_root_path.exists():
        print(f"Error: ViPE results root path '{args.vipe_results_root_path}' does not exist.")
        return 1

    # Set default output path
    if args.output is None:
        args.output = args.vipe_results_root_path.parent / f"{args.vipe_results_root_path.name}_multiview_colmap"

    convert_vipe_multiview_to_colmap(args.vipe_results_root_path, args.output, args.depth_step, args.use_slam_map)
    return 0


if __name__ == "__main__":
    exit(main())
