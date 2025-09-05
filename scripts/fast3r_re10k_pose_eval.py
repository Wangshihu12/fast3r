# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

#!/usr/bin/env python3
"""
fast3r_re10k_pose_eval_multi_gpu.py

1) Root set to /home/jianingy/research/fast3r/src via rootutils.
2) Splits RealEstate10K test folders between 2 GPUs in parallel (by default).
3) Loads & runs DUSt3R model on each GPU, aggregates final results.
4) Allows evaluating only a subset of scene folders (via --subset_file).
5) Correctly parses RealEstate10K extrinsics as c2w.
"""

import os
import glob
import random
import time
import copy
import math
import json
from collections import defaultdict
from multiprocessing import get_context

import numpy as np
from numpy.linalg import inv
import torch
import hydra
import open3d as o3d
import trimesh
from omegaconf import OmegaConf
from PIL import Image
from tqdm import tqdm

# For CLI
import argparse

# Attempt pretty console table with 'rich'
try:
    from rich.table import Table
    from rich.console import Console
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

# Rootutils: set project root => /home/jianingy/research/fast3r/src
import rootutils
rootutils.setup_root(
    "/home/jianingy/research/fast3r/src",
    indicator=".project-root",  # or remove if not needed
    pythonpath=True
)

# Project-specific imports
from fast3r.models.multiview_dust3r_module import MultiViewDUSt3RLitModule
from fast3r.dust3r.inference_multiview import inference
from fast3r.dust3r.model import FlashDUSt3R
from fast3r.dust3r.utils.image import rgb, imread_cv2
from fast3r.dust3r.datasets.utils.transforms import ImgNorm
import fast3r.dust3r.datasets.utils.cropping as cropping

from lightning.pytorch.utilities.deepspeed import convert_zero_checkpoint_to_fp32_state_dict


########################
# 1) Utility: fix old references in config
########################
def replace_dust3r_in_config(cfg):
    """
    递归替换配置文件中旧的dust3r模块引用为fast3r.dust3r模块引用。
    
    此函数用于修复配置文件中可能存在的旧模块路径引用，
    确保所有dust3r相关的导入路径都指向正确的fast3r.dust3r模块。
    
    :param cfg: 配置字典对象，可能包含嵌套的字典和字符串值
    :return: 更新后的配置字典，所有dust3r.引用已替换为fast3r.dust3r.
    """
    # 遍历配置字典中的每个键值对
    for key, value in cfg.items():
        # 如果值是字典类型，递归处理嵌套的配置
        if isinstance(value, dict):
            replace_dust3r_in_config(value)
        # 如果值是字符串类型，检查是否需要替换模块路径
        elif isinstance(value, str):
            # 检查字符串中是否包含"dust3r."但还没有"fast3r.dust3r."
            # 避免重复替换已经正确的路径
            if "dust3r." in value and "fast3r.dust3r." not in value:
                # 将"dust3r."替换为"fast3r.dust3r."
                cfg[key] = value.replace("dust3r.", "fast3r.dust3r.")
    return cfg


########################
# 2) Crop & Resize
########################
def crop_resize_if_necessary(
    image,
    intrinsics_3x3,
    target_resolution=(512, 288),
    rng=None,
    info=None
):
    """
    根据主点位置裁剪图像并缩放到目标分辨率。
    
    此函数围绕图像的主点（principal point）进行裁剪，然后缩放到指定分辨率。
    如果图像是竖屏方向（高度>宽度），会自动调整目标分辨率为(288×512)。
    
    :param image: 输入图像，可以是numpy数组或PIL Image对象
    :param intrinsics_3x3: 3x3相机内参矩阵，包含焦距和主点信息
    :param target_resolution: 目标分辨率元组，默认为(512, 288)
    :param rng: 随机数生成器（未使用）
    :param info: 额外信息（未使用）
    :return: 处理后的图像和内参矩阵的元组 (image_out, intrinsics_out)
    """
    # 如果输入是numpy数组，转换为PIL Image对象
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    # 获取原始图像的宽度和高度
    W_org, H_org = image.size
    # 从内参矩阵中提取主点坐标 (cx, cy)
    cx, cy = int(round(intrinsics_3x3[0, 2])), int(round(intrinsics_3x3[1, 2]))

    # 计算主点到图像边缘的最小距离，确保裁剪区域不超出图像边界
    min_margin_x = min(cx, W_org - cx)  # 水平方向最小边距
    min_margin_y = min(cy, H_org - cy)  # 垂直方向最小边距

    # 计算裁剪边界框，以主点为中心的正方形区域
    left = cx - min_margin_x      # 左边界
    top = cy - min_margin_y       # 上边界
    right = cx + min_margin_x     # 右边界
    bottom = cy + min_margin_y    # 下边界
    crop_bbox = (left, top, right, bottom)

    # 使用裁剪边界框裁剪图像和内参矩阵
    image_c, _, intrinsics_c = cropping.crop_image_depthmap(
        image,
        None,  # 深度图为None
        intrinsics_3x3,
        crop_bbox
    )

    # 检查裁剪后图像的朝向
    W_c, H_c = image_c.size
    if H_c > W_c:
        # 如果是竖屏方向（高度>宽度），交换目标分辨率
        target_resolution = (target_resolution[1], target_resolution[0])

    # 将裁剪后的图像缩放到目标分辨率
    image_rs, _, intrinsics_rs = cropping.rescale_image_depthmap(
        image_c, None, intrinsics_c, np.array(target_resolution)
    )
    
    # 计算缩放后的相机内参矩阵
    intrinsics2 = cropping.camera_matrix_of_crop(
        intrinsics_rs, image_rs.size, target_resolution, offset_factor=0.5
    )
    
    # 计算最终的裁剪边界框
    final_bbox = cropping.bbox_from_intrinsics_in_out(
        intrinsics_rs, intrinsics2, target_resolution
    )
    
    # 执行最终的裁剪操作
    image_out, _, intrinsics_out = cropping.crop_image_depthmap(
        image_rs, None, intrinsics_rs, final_bbox
    )

    # 返回处理后的图像和对应的内参矩阵
    return image_out, intrinsics_out


########################
# 3) Worker function: processes a subset of folders on a given GPU
########################
def process_folders(args):
    """
    多进程工作函数：在指定GPU上处理视频文件夹子集并评估相机姿态。
    
    此函数是多进程评估的核心工作单元，每个进程负责处理分配给它的视频文件夹。
    函数会加载模型、处理数据、运行推理并评估相机姿态精度。
    
    :param args: 包含以下参数的元组：
        - video_folders: 要处理的视频文件夹列表
        - device_id: GPU设备ID
        - re10k_video_root: RealEstate10K视频数据根目录
        - re10k_txt_root: RealEstate10K文本标注根目录
        - checkpoint_path: 模型检查点文件路径
        - output_folder: 输出结果文件夹路径
    :return: 包含每个文件夹最终评估指标的字典列表
    """
    # 解包参数元组
    (video_folders, device_id,
     re10k_video_root, re10k_txt_root,
     checkpoint_path, output_folder) = args

    # 设置计算设备（GPU或CPU）
    device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    print(f"[Process GPU {device_id}] => device = {device}")

    # 1) 加载模型
    print(f"[Process GPU {device_id}] Loading checkpoint: {checkpoint_path}")
    # 从检查点目录加载Hydra配置文件
    cfg_path = os.path.join(os.path.dirname(checkpoint_path), "../.hydra/config.yaml")
    cfg = OmegaConf.load(cfg_path)
    # 修复配置中的旧模块引用
    cfg.model.net = replace_dust3r_in_config(cfg.model.net)

    # 根据模型结构设置不同的配置参数
    if "encoder_args" in cfg.model.net:
        # 如果存在encoder_args，设置patch embedding类和landscape_only参数
        cfg.model.net.encoder_args.patch_embed_cls = "PatchEmbedDust3R"
        cfg.model.net.head_args.landscape_only = False
    else:
        # 否则直接设置网络参数
        cfg.model.net.patch_embed_cls = "PatchEmbedDust3R"
        cfg.model.net.landscape_only = False

    # 设置解码器参数：启用随机图像索引嵌入，禁用注意力偏置
    cfg.model.net.decoder_args.random_image_idx_embedding = True
    cfg.model.net.decoder_args.attn_bias_for_inference_enabled = False

    # 使用Hydra实例化模型（不包含训练和验证损失函数）
    lit_module = hydra.utils.instantiate(
        cfg.model, train_criterion=None, validation_criterion=None
    )

    # 从检查点加载预训练模型
    lit_module = MultiViewDUSt3RLitModule.load_from_checkpoint(
        checkpoint_path=checkpoint_path,
        net=lit_module.net,
        train_criterion=lit_module.train_criterion,
        validation_criterion=lit_module.validation_criterion
    )
    # 设置为评估模式
    lit_module.eval()
    # 将模型移动到指定设备
    model = lit_module.net.to(device)
    # 可选：使用torch.compile优化模型（已注释）
    # model = torch.compile(model)

    # 初始化结果列表
    results_list = []

    # 2) 对每个文件夹进行处理：采样帧 -> 运行推理 -> 评估姿态
    for vid_folder in tqdm(video_folders, desc=f"[GPU {device_id}] Evaluate"):
        # 构建视频文件夹路径
        folder_path = os.path.join(re10k_video_root, vid_folder)
        if not os.path.isdir(folder_path):
            continue

        # 构建对应的文本标注文件路径
        txt_path = os.path.join(re10k_txt_root, vid_folder + ".txt")
        if not os.path.exists(txt_path):
            continue

        # 读取文本标注文件
        with open(txt_path, "r") as f:
            txt_lines = f.read().strip().split("\n")
        if len(txt_lines) <= 1:
            continue
        txt_lines = txt_lines[1:]  # 跳过第一行（URL）

        # 解析文本行，构建帧ID到数据列的映射
        lines_map = {}
        for line in txt_lines:
            parts = line.strip().split()
            # 期望至少19列数据
            if len(parts) < 19:
                continue
            frame_id = parts[0]
            lines_map[frame_id] = parts

        # 获取文件夹中的所有jpg图像文件
        frame_files = sorted(glob.glob(os.path.join(folder_path, "*.jpg")))
        if len(frame_files) < 2:
            continue

        # 从每个文件夹中随机采样最多10帧
        n_to_sample = min(10, len(frame_files))
        sampled_frames = random.sample(frame_files, n_to_sample)
        sampled_frames.sort()  # 按文件名排序

        # 构建选中的视图数据
        selected_views = []
        for frame_path in sampled_frames:
            # 获取文件名（不含扩展名）
            basename = os.path.splitext(os.path.basename(frame_path))[0]
            if basename not in lines_map:
                continue

            # 获取该帧的标注数据
            columns = lines_map[basename]
            # 解析内参：fx, fy, cx, cy
            fx = float(columns[1])  # x方向焦距
            fy = float(columns[2])  # y方向焦距
            cx = float(columns[3])  # x方向主点
            cy = float(columns[4])  # y方向主点

            # 解析外参：行主序3×4矩阵 -> 构建4×4矩阵 -> 求逆得到c2w变换
            extrinsic_val = [float(v) for v in columns[7:19]]  # 12个浮点数
            extrinsic = np.array(extrinsic_val, dtype=np.float64).reshape(3, 4)
            # 构建4×4齐次变换矩阵
            pose_4x4 = np.eye(4, dtype=np.float32)
            pose_4x4[:3, :3] = extrinsic[:3, :3]  # 旋转部分
            pose_4x4[:3, 3]  = extrinsic[:3, 3]   # 平移部分（最后一列）
            # 求逆得到相机到世界坐标系的变换矩阵
            poses_c2w_gt = inv(pose_4x4).astype(np.float32)

            # 加载图像
            img_rgb = imread_cv2(frame_path)
            if img_rgb is None:
                continue

            # 获取原始图像尺寸
            H_org, W_org = img_rgb.shape[:2]
            # 构建3×3内参矩阵K
            K_3x3 = np.array([
                [fx * W_org, 0.0,       cx * W_org],  # fx缩放后，cx缩放后
                [0.0,        fy * H_org, cy * H_org],  # fy缩放后，cy缩放后
                [0.0,        0.0,       1.0]           # 齐次坐标
            ], dtype=np.float32)

            # 裁剪和缩放图像到目标分辨率
            pil_img = Image.fromarray(img_rgb)
            final_img_pil, final_intrinsics_3x3 = crop_resize_if_necessary(
                pil_img, K_3x3, target_resolution=(512, 288)
            )
            # 图像归一化处理
            tensor_chw = ImgNorm(final_img_pil)

            # 将数据移动到GPU并构建视图字典
            view_dict = {
                "img": tensor_chw.unsqueeze(0).to(device),              # 图像张量 (1,3,H,W)
                "camera_pose": torch.from_numpy(poses_c2w_gt).unsqueeze(0).to(device),  # 相机姿态 (1,4,4)
                "camera_intrinsics": torch.from_numpy(final_intrinsics_3x3).unsqueeze(0).to(device),  # 内参矩阵 (1,3,3)
                "dataset": ["RealEstate10K"],  # 数据集名称
                "true_shape": torch.tensor([[final_img_pil.size[1], final_img_pil.size[0]]], device=device),  # 真实图像尺寸
            }
            selected_views.append(view_dict)

        # 如果选中的视图少于2个，跳过该文件夹
        if len(selected_views) < 2:
            continue

        # 运行多视图推理
        output = inference(
            selected_views,
            model=model,
            device=device,
            dtype=torch.float32,
            verbose=False,
            profiling=False
        )

        # 评估相机姿态精度
        pose_results = lit_module.evaluate_camera_poses(
            views=output["views"],      # 输入视图
            preds=output["preds"],      # 预测结果
            niter_PnP=100,              # PnP算法迭代次数
            focal_length_estimation_method='first_view_from_global_head'  # 焦距估计方法
        )
        
        # 如果评估结果不为空，保存结果
        if len(pose_results) > 0:
            metrics_dict = pose_results[0]
            metrics_dict["video_name"] = vid_folder  # 添加视频名称

            # 保存结果到文件
            out_path = os.path.join(output_folder, f"{vid_folder}.txt")
            with open(out_path, "w") as ff:
                ff.write(str(metrics_dict))

            results_list.append(metrics_dict)

    # 返回所有文件夹的评估结果
    return results_list


########################
# 4) The main: splits data for 2 GPUs, spawns processes, aggregates final metrics
########################
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset_file", type=str, default=None,
                        help="Optional path to a text file with subset folder names to evaluate")
    parser.add_argument("--gpu_count", type=int, default=2, help="Number of GPUs to use")
    args = parser.parse_args()

    # Setup paths
    re10k_video_root = "/data/jianingy/RealEstate10K/videos/test"
    re10k_txt_root   = "/data/jianingy/RealEstate10K/test"
    output_folder    = "/home/jianingy/research/fast3r/notebooks/RealEstate10K_eval"
    os.makedirs(output_folder, exist_ok=True)

    # Checkpoint
    checkpoint_dir = "/data/jianingy/dust3r_data/fast3r_checkpoints/super_long_training_5175604"
    possible_dir = os.path.join(checkpoint_dir, "checkpoints", "last.ckpt")
    if os.path.isdir(possible_dir):
        # Convert zero checkpoint
        ckpt_agg = os.path.join(checkpoint_dir, "checkpoints", "last_aggregated.ckpt")
        if not os.path.exists(ckpt_agg):
            convert_zero_checkpoint_to_fp32_state_dict(possible_dir, ckpt_agg, tag=None)
        CKPT_PATH = ckpt_agg
    else:
        CKPT_PATH = os.path.join(checkpoint_dir, "checkpoints", "last.ckpt")

    # All video folders
    all_folders = sorted(os.listdir(re10k_video_root))
    all_folders = [f for f in all_folders if os.path.isdir(os.path.join(re10k_video_root, f))]

    # If user specified a subset file, only keep those folders
    if args.subset_file and os.path.exists(args.subset_file):
        with open(args.subset_file, "r") as f:
            subset_scenes = set(line.strip() for line in f if line.strip())
        all_folders = [fd for fd in all_folders if fd in subset_scenes]

    # If no folders remain, just exit
    if not all_folders:
        print("No matching folders found. Exiting.")
        return

    # Split in 'args.gpu_count' parts. By default =2
    n_gpus = args.gpu_count
    chunk_size = math.ceil(len(all_folders) / n_gpus)
    subfolders_list = []
    for i in range(n_gpus):
        start_i = i * chunk_size
        end_i = start_i + chunk_size
        subfolders_list.append(all_folders[start_i:end_i])

    # We'll run n_gpus processes in parallel
    tasks = []
    for i in range(n_gpus):
        if subfolders_list[i]:
            tasks.append((subfolders_list[i], i, re10k_video_root, re10k_txt_root, CKPT_PATH, output_folder))

    ctx = get_context("spawn")  # or "fork" if on Linux
    pool = ctx.Pool(processes=len(tasks))
    async_results = []
    for arg_tuple in tasks:
        ar = pool.apply_async(process_folders, (arg_tuple,))
        async_results.append(ar)

    # Collect
    all_results = []
    for ar in async_results:
        subset_res = ar.get()  # each is a list of metrics
        all_results.extend(subset_res)

    pool.close()
    pool.join()

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    #  Aggregate
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    aggregator = defaultdict(list)
    # Typical keys from evaluate_camera_poses
    metric_keys = ["RRA_at_5","RRA_at_15","RRA_at_30","RTA_at_5","RTA_at_15","RTA_at_30","mAA_30"]

    for res in all_results:
        for k in metric_keys:
            if k in res:
                aggregator[k].append(float(res[k]))

    final_means = {}
    for k in metric_keys:
        vals = aggregator.get(k, [])
        if vals:
            final_means[k] = sum(vals)/len(vals)
        else:
            final_means[k] = float("nan")

    # Print summary
    if RICH_AVAILABLE:
        console = Console()
        table = Table(title="RealEstate10K Pose Metrics Summary (Multi-GPU aggregated)")
        table.add_column("Metric", justify="left")
        table.add_column("Mean Value", justify="right")
        for k in metric_keys:
            val = final_means[k]
            table.add_row(k, f"{val:.4f}")
        console.print(table)
    else:
        print("Final Means for RealEstate10K Pose:")
        for k in metric_keys:
            print(f"{k}: {final_means[k]:.4f}")

    print(f"[Main] Done! Processed {len(all_results)} video folders total.")


if __name__ == "__main__":
    main()
