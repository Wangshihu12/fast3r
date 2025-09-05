# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any, Dict, List, Optional, Tuple

import hydra
import lightning as L
import rootutils
import torch
import signal  # noqa: F401
from lightning import Callback, LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig, OmegaConf

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
# ------------------------------------------------------------------------------------ #
# the setup_root above is equivalent to:
# - adding project root dir to PYTHONPATH
#       (so you don't need to force user to install project as a package)
#       (necessary before importing any local modules e.g. `from src import utils`)
# - setting up PROJECT_ROOT environment variable
#       (which is used as a base for paths in "configs/paths/default.yaml")
#       (this way all filepaths are the same no matter where you run the code)
# - loading environment variables from ".env" in root dir
#
# you can remove it if you:
# 1. either install project as a package or move entry files to project root dir
# 2. set `root_dir` to "." in "configs/paths/default.yaml"
#
# more info: https://github.com/ashleve/rootutils
# ------------------------------------------------------------------------------------ #

from fast3r.utils import (
    RankedLogger,
    extras,
    get_metric_value,
    instantiate_callbacks,
    instantiate_loggers,
    log_hyperparameters,
    task_wrapper,
)

log = RankedLogger(__name__, rank_zero_only=True)

def python_eval_resolver(code: str):
    return eval(code)


# Register the resolver with OmegaConf
# usage: ${python_code:1 + 1} in yaml
OmegaConf.register_new_resolver("python_eval", python_eval_resolver)


@task_wrapper
def train(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    训练模型的主函数。可以选择性地在测试集上进行评估，使用训练过程中获得的最佳权重。
    
    此方法被可选的@task_wrapper装饰器包装，用于控制失败时的行为。
    对于多运行实验、保存崩溃信息等场景非常有用。

    :param cfg: 由Hydra组成的DictConfig配置对象
    :return: 包含指标和所有实例化对象字典的元组
    """
    # 为pytorch、numpy和python.random中的随机数生成器设置种子
    # 确保实验的可重复性
    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)

    # 实例化数据模块 - 负责数据加载和预处理
    log.info(f"Instantiating datamodule <{cfg.data.data_module._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data.data_module)

    # 实例化模型 - 神经网络模型
    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    # 实例化回调函数 - 用于训练过程中的各种钩子函数
    # 如早停、模型检查点保存、学习率调度等
    log.info("Instantiating callbacks...")
    callbacks: List[Callback] = instantiate_callbacks(cfg.get("callbacks"))

    # 实例化日志记录器 - 用于记录训练过程和指标
    # 如TensorBoard、WandB、MLflow等
    log.info("Instantiating loggers...")
    logger: List[Logger] = instantiate_loggers(cfg.get("logger"))

    # 实例化训练器 - PyTorch Lightning的核心训练组件
    # 负责管理训练循环、验证、测试等
    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

    # 创建包含所有实例化对象的字典，便于后续使用和调试
    object_dict = {
        "cfg": cfg,           # 配置对象
        "datamodule": datamodule,  # 数据模块
        "model": model,       # 模型
        "callbacks": callbacks,    # 回调函数列表
        "logger": logger,     # 日志记录器列表
        "trainer": trainer,   # 训练器
    }

    # 如果配置了日志记录器，则记录超参数
    if logger:
        log.info("Logging hyperparameters!")
        log_hyperparameters(object_dict)

    # 如果配置中指定需要训练，则开始训练过程
    if cfg.get("train"):
        log.info("Starting training!")
        # 使用指定的检查点路径（如果有）开始训练
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path"))

    # 获取训练过程中的指标
    train_metrics = trainer.callback_metrics

    # 如果配置中指定需要测试，则开始测试过程
    if cfg.get("test"):
        log.info("Starting testing!")
        # 获取最佳检查点路径
        ckpt_path = trainer.checkpoint_callback.best_model_path
        if ckpt_path == "":
            # 如果没有找到最佳检查点，使用当前权重进行测试
            log.warning("Best ckpt not found! Using current weights for testing...")
            ckpt_path = None
        # 使用最佳检查点进行测试
        trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path)
        log.info(f"Best ckpt path: {ckpt_path}")

    # 获取测试过程中的指标
    test_metrics = trainer.callback_metrics

    # 合并训练和测试指标
    metric_dict = {**train_metrics, **test_metrics}

    # 返回指标字典和对象字典
    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    """Main entry point for training.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Optional[float] with optimized metric value.
    """
    # apply extra utilities
    # (e.g. ask for tags if none are provided in cfg, print cfg tree, etc.)
    extras(cfg)

    # train the model
    metric_dict, _ = train(cfg)

    # safely retrieve metric value for hydra-based hyperparameter optimization
    metric_value = get_metric_value(
        metric_dict=metric_dict, metric_name=cfg.get("optimized_metric")
    )

    # return optimized metric
    return metric_value


if __name__ == "__main__":
    main()
