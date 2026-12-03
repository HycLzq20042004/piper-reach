# PiPER Reach 强化学习项目

基于官方 Isaac Lab **v3.0.0** 和 Newton / MuJoCo-Warp 的独立单臂到达任务。
使用现有 PiPER 的模型副本训练六关节 PPO 策略，为后续抓取红色方块、放入绿色桶准备控制基础。

## 启动

在 PowerShell 中进入项目：

```powershell
cd C:\Users\huang\Documents\ChatGPT\isaac\piper_reach

# 从头训练：512 个并行环境、600 次迭代，观察其中 4 个环境
.\Train-Reach.cmd

# 实时播放最新 Checkpoint：一个机械臂
.\Play-Reach.cmd

# 256 个独立目标的到达及稳定保持测试
.\Evaluate-Reach.cmd
```

这些脚本也可以直接双击。绿色球表示目标点，橙色小球表示夹爪中心。每回合持续 4 秒，
机械臂到达后应稳定保持，下一回合重新采样目标。可在启动脚本的终端按 Ctrl+C 退出。

通用入口 Piper.cmd 会切换到本项目目录，调用便携 uv，使用自己的 .venv 和锁文件，
并仅为子进程设置 UTF-8。它不依赖系统 Python 或永久 PATH。

```powershell
# 官方统一训练入口
.\Piper.cmd isaaclab train --task Isaac-PiPER-Reach-v0 --num_envs 512 --viz newton_gl --max_visible_envs 4 physics=newton_mjwarp

# 播放最新策略
.\Piper.cmd isaaclab play --task Isaac-PiPER-Reach-v0 --checkpoint latest --num_envs 1 --viz newton_gl --real-time physics=newton_mjwarp

# 从最新 Checkpoint 继续训练
.\Piper.cmd isaaclab train --task Isaac-PiPER-Reach-v0 --checkpoint latest --max_iterations 300 --num_envs 512 --viz newton_gl --max_visible_envs 4 physics=newton_mjwarp

# 指定目标：底座坐标系，单位米
.\Piper.cmd isaaclab play --task Isaac-PiPER-Reach-v0 --checkpoint latest --num_envs 1 --viz newton_gl --real-time physics=newton_mjwarp env.commands.ee_pose.ranges.pos_x=[0.30,0.30] env.commands.ee_pose.ranges.pos_y=[0.05,0.05] env.commands.ee_pose.ranges.pos_z=[0.25,0.25]

# TensorBoard：http://127.0.0.1:6006
.\Piper.cmd python -m tensorboard.main --logdir logs/rsl_rl --host 127.0.0.1
```

## 任务定义

- 任务名：Isaac-PiPER-Reach-v0，本项目自己的任务注册。
- 工作流：Manager-based，RSL-RL PPO，六个关节位置动作。
- 观测：六关节相对位置、速度、目标位置、夹爪中心到目标的误差和上次动作，共 24 维。
- 末端点：gripper_base 局部坐标 (0, 0, 0.12) 米，沿用现有项目的夹爪中心定义。
- 目标空间：底座坐标下 X=0.22–0.40、Y=-0.14–0.14、Z=0.16–0.36 米。
- 控制周期：60 Hz；物理步长 1/120 秒，每步 Newton 内部使用两个子步。
- 每回合 4 秒，目标保持固定。奖励鼓励接近、精确定位和减少动作抖动。
- 双指保持开度；底座固定，重力、自碰撞和桌面碰撞开启。
- 当前任务学习位置到达，夹爪朝向自由；观测使用仿真状态，后续可加入视觉。

策略直接输出六关节指令。scripts/check_model.py 的离线 IK 只检查目标可达性，不参与策略控制。

## 资产与隔离

来源：D:\IsaacSim\projects\PiPER_OfficialV2_04\assets\original\assets

- assets/piper/：原样归档的 URDF、STL、USD 和许可证副本，19 个文件有 SHA256 清单。
- src/piper_reach/assets/data/piper/piper.usdc：独立、自包含的 Newton 训练模型。
- scripts/prepare_assets.py：可重复执行的模型准备步骤。

准备步骤保留可视网格、关节、质量和来源惯量，展开 USD 实例，
把碰撞 API 从 Xform 分组移动到实际 Mesh，每个连杆使用一个保守凸包。
这是到达任务的碰撞近似；后续抓取应细化双指和桶的碰撞形状。
Newton 会在运行时检查惯量并修正不合法值，相关提示保存在训练日志及 summary.json 中。

原 PiPER 项目、Isaac Sim 6.2 和 Cartpole 环境保持独立。训练不访问原 PiPER 模型目录。
本项目通过官方生成器生成，引用相邻的 Isaac Lab v3.0.0 源码，拥有独立 .venv 和 uv.lock。
移动这两个目录时应保留相对位置。

## 检查与评估

```powershell
# 底座、夹爪保持、URDF/USD 末端一致性和目标几何可达性
.\Piper.cmd python scripts/check_model.py

# 原始资产和归档副本完整性
.\Piper.cmd python scripts/verify_preservation.py

# 任务注册、资产自包含性、十个碰撞网格
.\Piper.cmd --with pytest python -m pytest tests -q

# 代码检查
.\Piper.cmd --with ruff ruff format --check src scripts tests
.\Piper.cmd --with ruff ruff check src scripts tests
```

评估使用 256 个固定新目标，包含空间八个角点和中心，对训练策略和零动作基线使用
同样的关节初始状态。报告到达比例、连续保持 0.5 秒的比例、最终误差和最后一秒误差。
精度结果对应本仿真配置和测试工作空间。

结果文件：

- logs/rsl_rl/piper_reach/：Checkpoint、环境参数、PPO 参数、TensorBoard 和策略导出。
- evidence/model-check.json：模型动态检查。
- evidence/evaluation.json：最终独立评估，含逐目标误差。
- evidence/training-results.png：训练曲线及评估误差曲线。
- evidence/summary.json：版本、训练指标、资源占用和惯量检查。
- evidence/source-preservation.json：源资产与归档副本完整性。
- evidence/train.log：训练过程和后端信息。

## 后续抓放任务

1. 增加末端朝向目标，学习保持适合抓取的夹爪姿态。
2. 细化双指碰撞、摩擦和夹爪动作，加入红色方块，训练接近、夹紧和抬升。
3. 加入有内部空间和底部碰撞的绿色桶，训练移动到桶上方和松爪放置。
4. 最后加入相机观测、位置与质量随机化、动作延迟等因素。

扩展时保留 Reach 任务及其 Checkpoint，使用新的任务名和实验目录。

本次完成情况见 [训练与验证结果](训练与验证结果.txt)。本次自动打开的后台回放可双击 Stop-Reach.cmd 停止。
