# 仙宫云自动训练

本项目使用仙宫云官方 Open API 管理已有实例的开机、状态查询和关机释放 GPU，使用 OpenSSH 上传数据、执行训练并取回 LoRA。API 端点以官方 [XGC API Playground](https://api-playground.xiangongyun.com/) 为准。

## 安全边界

- Caption 为模板或图片少于 `MIN_CLOUD_TRAIN_IMAGES` 时拒绝云训练。
- 缺少 API Token、实例 ID、SSH 私钥或本机 `ssh/scp` 时，在开机前失败。
- 网页只在用户点击“开始仙宫云训练（会产生费用）”并确认后提交。
- 成功和失败都会调用 `/open/instance/shutdown_release_gpu`，随后轮询到关机状态。
- GPU 释放后不再产生 GPU 费用；仙宫云说明已用系统盘仍按其存储费率计费。
- 不使用 API 返回的明文密码做无人值守登录，只接受 SSH 私钥。

## 配置

把 `.env.xiangong.example` 的字段复制到 `.env`：

1. `XIANGONG_API_TOKEN`：仙宫云 Open API 访问令牌。
2. `XIANGONG_INSTANCE_ID`：已部署、已完成环境安装的实例 ID。
3. `XIANGONG_SSH_KEY_PATH`：本机私钥绝对路径；对应公钥需配置到实例。
4. `XIANGONG_PROJECT_ROOT`：云端已安装项目目录，默认 `/root/xiangong_video_lora_v1`。

云端项目需先执行一次 `bash scripts/install_cloud.sh`。之后每个任务会上传 `training/` 和 `metadata.csv`，运行 `scripts/train_dataset.py`，下载 `final/` 和训练日志，校验 LoRA 张量，然后释放 GPU。

每个任务保存 `cloud-lifecycle.json`，可审计实例检查、开机、上传、训练、结果下载和 GPU 释放事件。
