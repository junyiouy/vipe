# Multiview优化配置指南

## 概述

现在支持**灵活的内参和rig优化配置**，您可以根据需要选择：
1. **固定模式**：使用JSON中的预设值（高精度，快速）
2. **优化模式**：通过BA优化参数（适应性强）
3. **混合模式**：任意组合固定/优化

## 🎯 使用场景

### 1. JSON固定模式 (推荐用于已标定数据)
- **适用场景**：有准确的标定数据，追求速度和精度
- **特点**：内参和rig都使用JSON中的预设值，不被优化

```bash
python run.py --config-name=waymo_with_json_intrinsics \
  streams.base_path=/path/to/waymo/mp4/folder \
  streams.sensor_params_path=/path/to/sensor_params.json
```

### 2. 完全优化模式 (适用于不确定标定精度时)
- **适用场景**：标定数据不确定，希望通过优化提高精度
- **特点**：内参由GeoCalib估计，rig初始化为单位变换，都会被优化

```bash
python run.py --config-name=waymo_with_optimization \
  streams.base_path=/path/to/waymo/mp4/folder \
  streams.sensor_params_path=/path/to/sensor_params.json
```

### 3. 混合模式示例

#### 3a. 固定内参，优化rig
- **适用场景**：内参标定准确，但rig可能有误差

```bash
python run.py --config-name=waymo_with_json_intrinsics \
  streams.use_json_intrinsics=true \
  streams.use_json_rig=false \
  pipeline.slam.optimize_rig_rotation=true \
  streams.base_path=/path/to/data \
  streams.sensor_params_path=/path/to/sensor_params.json
```

#### 3b. 优化内参，固定rig
- **适用场景**：rig标定准确，但内参需要微调

```bash
python run.py --config-name=waymo_with_json_intrinsics \
  streams.use_json_intrinsics=false \
  streams.use_json_rig=true \
  pipeline.slam.optimize_intrinsics=true \
  streams.base_path=/path/to/data \
  streams.sensor_params_path=/path/to/sensor_params.json
```

## 🛠 配置参数详解

### Stream配置参数
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `use_json_intrinsics` | `true` | `true`: 使用JSON内参，`false`: GeoCalib估计 |
| `use_json_rig` | `true` | `true`: 使用JSON rig，`false`: 初始化为单位变换 |

### Pipeline配置参数
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `pipeline.slam.optimize_intrinsics` | `false` | 是否在BA中优化内参 |
| `pipeline.slam.optimize_rig_rotation` | `false` | 是否在BA中优化rig |

## 📊 数据流对比

### 固定模式数据流
```
JSON → CustomMultiviewStream → AssignAttributesProcessor → VideoFrame → BA(固定)
```

### 优化模式数据流
```
JSON → CustomMultiviewStream(跳过) → 无预设 → GeoCalib → VideoFrame → BA(优化)
```

## 🎨 配置文件模板

### 固定模式配置 (waymo_with_json_intrinsics.yaml)
```yaml
defaults:
  - pipeline: default
  - streams: custom_multiview_stream

streams:
  use_json_intrinsics: true   # 使用JSON内参
  use_json_rig: true          # 使用JSON rig

pipeline:
  slam:
    optimize_intrinsics: false # 不优化内参
    optimize_rig_rotation: false # 不优化rig
```

### 优化模式配置 (waymo_with_optimization.yaml)
```yaml
defaults:
  - pipeline: default
  - streams: custom_multiview_stream

streams:
  use_json_intrinsics: false  # GeoCalib估计内参
  use_json_rig: false         # 优化rig

pipeline:
  slam:
    optimize_intrinsics: true  # 优化内参
    optimize_rig_rotation: true # 优化rig
```

## 🔍 实现细节

### 内参处理逻辑
1. **`use_json_intrinsics=true`**:
   - `CustomMultiviewStreamList` 解析JSON并设置内参到每帧
   - Pipeline检测到已有内参，跳过GeoCalib
   - BA中内参保持固定

2. **`use_json_intrinsics=false`**:
   - `CustomMultiviewStreamList` 不设置内参
   - Pipeline未检测到内参，使用GeoCalib估计
   - BA中优化内参（如果启用）

### Rig处理逻辑
1. **`use_json_rig=true`**:
   - 从JSON计算相对于基准相机的真实变换
   - 在BA terms中作为固定参数传递

2. **`use_json_rig=false`**:
   - 初始化为单位变换：`[0,0,0,0,0,0,1]`
   - 在BA中被优化（如果启用）

## ⚠️ 注意事项

1. **内参格式**: ViPE只使用`[fx,fy,cx,cy]`，畸变系数被忽略
2. **Rig语义**: 表示各相机相对于基准相机的变换
3. **优化稳定性**: 同时优化内参和rig可能不稳定，建议先固定一个
4. **计算成本**: 优化模式比固定模式计算量更大

## 🚀 快速开始

1. **如果您的标定数据可靠**，使用固定模式：
   ```bash
   python run.py --config-name=waymo_with_json_intrinsics \
     streams.base_path=/your/data/path \
     streams.sensor_params_path=/your/data/path/sensor_params.json
   ```

2. **如果您怀疑标定精度**，使用优化模式：
   ```bash
   python run.py --config-name=waymo_with_optimization \
     streams.base_path=/your/data/path \
     streams.sensor_params_path=/your/data/path/sensor_params.json
   ```

3. **如果您想实验不同组合**，使用命令行参数自定义配置。