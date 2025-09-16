import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from omegaconf import DictConfig

from vipe.ext.lietorch import SE3, stack
from vipe.utils.geometry import so3_matrix_to_quat
from vipe.utils.cameras import CameraType
from vipe.streams.base import MultiviewVideoList, StreamList, VideoStream, ProcessedVideoStream, CachedVideoStream, FrameAttribute, VideoFrame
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
        use_json_intrinsics: bool = True, # 是否使用JSON中的内参（False时由GeoCalib估计）
        use_json_rig: bool = True, # 是否使用JSON中的rig（False时将被优化）
    ) -> None:
        super().__init__()
        self.base_path = Path(base_path)
        self.sensor_params_path = Path(sensor_params_path)
        self.frame_range = range(frame_start, frame_end, frame_skip)
        self.cached = cached
        self.base_camera_name = base_camera_name
        self.use_json_intrinsics = use_json_intrinsics
        self.use_json_rig = use_json_rig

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

        # 3. 根据配置解析外参并计算 rig
        if self.use_json_rig:
            self.rig_data: SE3 = self._compute_rig()
            print(f"✅ 使用JSON中的rig数据 (固定)")
        else:
            # 创建单位变换rig，将由SLAM优化
            identity_se3_vecs = torch.zeros(self.n_views, 7)
            identity_se3_vecs[:, 6] = 1.0  # 四元数w分量设为1
            identity_se3_list = [SE3.InitFromVec(identity_se3_vecs[i]) for i in range(self.n_views)]
            self.rig_data = stack(identity_se3_list, dim=0)
            print(f"✅ 创建单位rig，将由SLAM优化")

        # 4. 根据配置解析内参
        if self.use_json_intrinsics:
            self.intrinsics_data: torch.Tensor = self._compute_intrinsics()
            print(f"✅ 使用JSON中的内参数据 (固定)")
        else:
            # 不设置内参，将由GeoCalib估计
            self.intrinsics_data = None
            print(f"✅ 内参将由GeoCalib估计")

    def _waymo_to_opencv_transform(self) -> torch.Tensor:
        """
        创建从Waymo相机坐标系到OpenCV相机坐标系的变换矩阵。
        
        Waymo Camera: X→前(镜头方向), Y→左, Z→上 (右手坐标系)
        OpenCV Camera: X→右, Y→下, Z→前
        
        变换关系:
        - OpenCV的Z(前) = Waymo的X(前)
        - OpenCV的X(右) = -Waymo的Y(左)  
        - OpenCV的Y(下) = -Waymo的Z(上)
        """
        # transform = torch.tensor([
        #     [0, -1,  0, 0],  # OpenCV的X(右) = -Waymo的Y(左)
        #     [0,  0, -1, 0],  # OpenCV的Y(下) = -Waymo的Z(上)  
        #     [1,  0,  0, 0],  # OpenCV的Z(前) = Waymo的X(前)
        #     [0,  0,  0, 1]
        # ], dtype=torch.float32)

        transform = torch.tensor([
            [1,  0,  0, 0],  # OpenCV X(right) = -Waymo Y(left)
            [0,  -1, 0, 0],  # OpenCV Y(down) = -Waymo Z(up)
            [0,  0,  -1, 0],  # OpenCV Z(front) = Waymo X(front)
            [0,  0,  0, 1]
        ], dtype=torch.float32)
        return transform

    def _debug_coordinate_transform(self, waymo_extrinsic: torch.Tensor, opencv_extrinsic: torch.Tensor, cam_name: str) -> None:
        """调试坐标变换，打印变换前后的姿态信息"""
        print(f"\n=== 坐标变换调试 - {cam_name} ===")
        print(f"Waymo外参平移向量: {waymo_extrinsic[:3, 3].tolist()}")
        print(f"OpenCV外参平移向量: {opencv_extrinsic[:3, 3].tolist()}")
        
        # 计算旋转角度变化
        waymo_rot = waymo_extrinsic[:3, :3]
        opencv_rot = opencv_extrinsic[:3, :3]
        print(f"Waymo旋转矩阵对角线: {torch.diag(waymo_rot).tolist()}")
        print(f"OpenCV旋转矩阵对角线: {torch.diag(opencv_rot).tolist()}")

    def _compute_rig(self) -> SE3:
        """
        计算每个相机相对于基准相机的 rig (SE3)。
        外参从Waymo坐标系转换到OpenCV坐标系后计算。
        rig_i = (T_world_base_camera).inv() * T_world_camera_i
        """
        base_camera_extrinsic_matrix: torch.Tensor | None = None
        all_camera_extrinsics_ordered: List[torch.Tensor] = []

        # 获取坐标系变换矩阵
        coord_transform = self._waymo_to_opencv_transform()

        # 提取所有相机的外参，并找到基准相机的外参
        for cam_name in self.camera_order:
            if cam_name in self.sensor_params:
                cam_params = self.sensor_params[cam_name]
                if cam_params["type"] == "camera" and "extrinsic" in cam_params:
                    waymo_extrinsic = torch.tensor(cam_params["extrinsic"], dtype=torch.float32)
                    opencv_extrinsic  = waymo_extrinsic @ torch.linalg.inv(coord_transform) 
                    # opencv_extrinsic = waymo_extrinsic
                    
                    # 调试输出（仅对前几个相机）
                    if len(all_camera_extrinsics_ordered) < 2:  
                        self._debug_coordinate_transform(waymo_extrinsic, opencv_extrinsic, cam_name)
                    
                    all_camera_extrinsics_ordered.append(opencv_extrinsic)
                    if cam_name == self.base_camera_name:
                        base_camera_extrinsic_matrix = opencv_extrinsic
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

    def _compute_intrinsics(self) -> torch.Tensor:
        """
        从传感器参数中解析内参
        返回: (n_views, 4) 张量，格式为 [fx, fy, cx, cy] (PINHOLE相机模型)
        """
        intrinsics_list: List[torch.Tensor] = []

        for cam_name in self.camera_order:
            if cam_name in self.sensor_params:
                cam_params = self.sensor_params[cam_name]
                if cam_params["type"] == "camera" and "camera_intrinsic" in cam_params:
                    # 解析内参矩阵 (3x3)
                    K_matrix = torch.tensor(cam_params["camera_intrinsic"], dtype=torch.float32)
                    fx, fy = K_matrix[0, 0], K_matrix[1, 1]
                    cx, cy = K_matrix[0, 2], K_matrix[1, 2]

                    # ViPE的PINHOLE相机模型只使用 [fx, fy, cx, cy] 4个参数
                    # 畸变系数在Waymo数据中存在，但ViPE的PINHOLE模型不使用
                    intrinsics = torch.tensor([fx, fy, cx, cy], dtype=torch.float32)
                    intrinsics_list.append(intrinsics)

                    print(f"相机 {cam_name} 内参: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")

                    # 如果有畸变系数，输出警告信息
                    if "camera_D" in cam_params and any(abs(d) > 1e-6 for d in cam_params["camera_D"]):
                        print(f"  警告：相机 {cam_name} 有畸变系数 {cam_params['camera_D']}，但ViPE PINHOLE模型将忽略")
                else:
                    raise ValueError(f"Camera '{cam_name}' missing intrinsic parameters.")
            else:
                raise ValueError(f"Camera '{cam_name}' not found in sensor_params.")

        return torch.stack(intrinsics_list, dim=0)

    def __len__(self) -> int:
        # 对于 MultiviewVideoList，我们将其视为一个单一的逻辑项
        return 1

    def __getitem__(self, index: int) -> MultiviewVideoList:
        if index != 0:
            raise IndexError("CustomMultiviewStreamList only contains one MultiviewVideoList item.")

        video_streams: List[VideoStream] = []
        for view_idx, view_path in enumerate(self.video_paths):
            stream: VideoStream = RawMp4Stream(view_path, seek_range=self.frame_range)

            # 根据配置决定是否设置预计算的内参
            processors = []
            if self.use_json_intrinsics and self.intrinsics_data is not None:
                from vipe.streams.base import AssignAttributesProcessor
                intrinsics_processor = AssignAttributesProcessor({
                    FrameAttribute.INTRINSICS: [self.intrinsics_data[view_idx]] * len(stream),
                    FrameAttribute.CAMERA_TYPE: [CameraType.PINHOLE] * len(stream)  # Waymo使用pinhole相机模型
                })
                processors.append(intrinsics_processor)

            # 始终包装为ProcessedVideoStream，即使processors为空
            stream = ProcessedVideoStream(stream, processors)

            if self.cached:
                stream = stream.cache(desc=f"Loading video {view_path.stem}", online=False)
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
