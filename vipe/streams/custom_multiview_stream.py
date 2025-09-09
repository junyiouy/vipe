import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from omegaconf import DictConfig

from vipe.ext.lietorch import SE3, stack
from vipe.utils.geometry import so3_matrix_to_quat
from vipe.streams.base import MultiviewVideoList, StreamList, VideoStream, ProcessedVideoStream, CachedVideoStream
from vipe.streams.raw_mp4_stream import RawMp4Stream # 导入 RawMp4Stream

class CustomMultiviewStreamList(StreamList):
    def __init__(
        self,
        base_path: str,
        sensor_params_path: str,
        frame_start: int,
        frame_end: int,
        frame_skip: int,
        cached: bool = False,
        base_camera_name: str = "FRONT", # 默认基准相机为 "FRONT"
    ) -> None:
        super().__init__()
        self.base_path = Path(base_path)
        self.sensor_params_path = Path(sensor_params_path)
        self.frame_range = range(frame_start, frame_end, frame_skip)
        self.cached = cached
        self.base_camera_name = base_camera_name

        # 1. 加载传感器参数 (JSON)
        with open(self.sensor_params_path, "r") as f:
            sensor_data = json.load(f)
        
        self.camera_order = sensor_data["sensor_params"]["camera_order"]
        self.sensor_params = sensor_data["sensor_params"]

        # 2. 确定视频文件路径和视图顺序
        self.video_paths: List[Path] = []
        for cam_name in self.camera_order:
            video_file = self.base_path / f"{cam_name}.mp4"
            if not video_file.exists():
                raise FileNotFoundError(f"Video file for camera '{cam_name}' not found at {video_file}")
            self.video_paths.append(video_file)
        
        self.n_views = len(self.video_paths)

        # 3. 解析外参并计算 rig
        self.rig_data: SE3 = self._compute_rig()

    def _compute_rig(self) -> SE3:
        """
        计算每个相机相对于基准相机的 rig (SE3)。
        外参是 T_world_camera (c2w)。
        rig_i = (T_world_base_camera).inv() * T_world_camera_i
        """
        base_camera_extrinsic_matrix: torch.Tensor | None = None
        all_camera_extrinsics_ordered: List[torch.Tensor] = []

        # 提取所有相机的外参，并找到基准相机的外参
        for cam_name in self.camera_order:
            if cam_name in self.sensor_params:
                cam_params = self.sensor_params[cam_name]
                if cam_params["type"] == "camera" and "extrinsic" in cam_params:
                    extrinsic_matrix = torch.tensor(cam_params["extrinsic"], dtype=torch.float32)
                    all_camera_extrinsics_ordered.append(extrinsic_matrix)
                    if cam_name == self.base_camera_name:
                        base_camera_extrinsic_matrix = extrinsic_matrix
            else:
                raise ValueError(f"Camera '{cam_name}' not found in sensor_params.")

        if base_camera_extrinsic_matrix is None:
            raise ValueError(f"Base camera '{self.base_camera_name}' not found in sensor_params or has no extrinsic.")

        # 将基准相机外参转换为 SE3
        base_translation = base_camera_extrinsic_matrix[:3, 3]
        base_rotation_quat = so3_matrix_to_quat(base_camera_extrinsic_matrix[:3, :3])
        base_se3_vec = torch.cat([base_translation, base_rotation_quat])
        T_w_base = SE3.InitFromVec(base_se3_vec)
        T_base_w = T_w_base.inv() # 世界到基准相机的变换

        rig_poses_list: List[SE3] = []
        for extrinsic_matrix in all_camera_extrinsics_ordered:
            translation = extrinsic_matrix[:3, 3]
            rotation_quat = so3_matrix_to_quat(extrinsic_matrix[:3, :3])
            se3_vec = torch.cat([translation, rotation_quat])
            T_w_ci = SE3.InitFromVec(se3_vec)
            rig_ci = T_base_w * T_w_ci # 计算相机 i 相对于基准相机的 rig
            rig_poses_list.append(rig_ci)

        # 将 rig_poses_list 转换为一个 SE3 批次
        return stack(rig_poses_list, dim=0)

    def __len__(self) -> int:
        # 对于 MultiviewVideoList，我们将其视为一个单一的逻辑项
        return 1

    def __getitem__(self, index: int) -> MultiviewVideoList:
        if index != 0:
            raise IndexError("CustomMultiviewStreamList only contains one MultiviewVideoList item.")

        video_streams: List[VideoStream] = []
        for view_path in self.video_paths:
            stream: VideoStream = RawMp4Stream(view_path, seek_range=self.frame_range)
            if self.cached:
                # ProcessedVideoStream 和 CachedVideoStream 用于处理和缓存流
                stream = ProcessedVideoStream(stream, []).cache(desc=f"Loading video {view_path.stem}", online=False)
            video_streams.append(stream)

        # 确保所有视频流的长度相同
        if not video_streams:
            raise ValueError("No video streams were loaded.")
        first_len = len(video_streams[0])
        for vs in video_streams:
            if len(vs) != first_len:
                raise ValueError("All video streams in a multiview list must have the same length.")

        return MultiviewVideoList(name=self.base_path.name, video_streams=video_streams, rig=self.rig_data)

    def stream_name(self, index: int) -> str:
        if index != 0:
            raise IndexError("CustomMultiviewStreamList only contains one MultiviewVideoList item.")
        return self.base_path.name
