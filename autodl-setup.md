# AutoDL 环境配置参考

本组使用 NVIDIA GeForce RTX 4090 D。下文以项目在数据盘、模型在 `/root/autodl-tmp/models/qwen3-4b` 为例。快照和 Python 环境已就绪时可直接复用。

## 1. 安装实验工程

新建实例时，镜像可参考 **Python 3.12、PyTorch 2.8.0、CUDA 12.8**。项目需要 Python 3.11 或更高版本；如果镜像已带 CUDA 版 PyTorch，不必重装。

在服务器终端进入项目根目录。首次部署可以用以下命令获取代码。已有项目时请进入现有目录，直接执行安装命令。

```bash
cd /root/autodl-tmp
git clone https://github.com/Highsun/KV-Cache-Quantization.git
cd KV-Cache-Quantization
python -m pip install -e ".[dev,models]"
```

这条命令会安装课程使用的 `transformers==4.57.3`。可用下面一行查看本机实际版本和显卡：

```bash
python -c "import platform, torch, transformers; print(platform.python_version(), torch.__version__, torch.version.cuda, transformers.__version__, torch.cuda.get_device_name() if torch.cuda.is_available() else 'GPU 不可用')"
```

## 2. 把模型放到数据盘

第一次下载时，在同一个终端开启 [AutoDL 学术加速](https://www.autodl.com/docs/network_turbo/)，再拉取课程指定的模型快照。已经下载好就直接去第 3 步。

```bash
source /etc/network_turbo
```

```bash
HF_ENDPOINT=https://huggingface.co HF_HUB_DISABLE_XET=1 hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c --local-dir /root/autodl-tmp/models/qwen3-4b --max-workers 1
```

我们遇到过两种下载错误：`Network is unreachable` 表示当时连不上站点，先确认在开启加速的终端重试；`429 Too Many Requests` 表示被限流，等几分钟再试即可，不用删除已下载的文件。

## 3. 验机并开始实验

先加载真实权重，算一次 GPU 前向：

```bash
python -c "import torch; from inference_labs.inference_lab_tools import load_qwen,qwen_forward; m=load_qwen('/root/autodl-tmp/models/qwen3-4b'); y=qwen_forward(m,[1,2,3],logits_to_keep=1).logits; print(torch.cuda.get_device_name(), y.device, 'finite:', torch.isfinite(y).all().item())"
```

输出应显示实际 GPU、CUDA 设备以及 `finite: True`。随后按[实验流程](workflow.md)完成 CPU 测试、真实张量试跑和正式测量。服务端使用独立的 vLLM 环境，见[服务复跑说明](docs/3号-vLLM对照.md)。每次重新测量都要保存环境、命令、输入及输出路径。
