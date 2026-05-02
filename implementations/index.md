# 工程实现索引 — Multi-Token Prediction

## 官方实现

| 仓库/权重 | 说明 |
|----------|------|
| [alpindale/multi-token-prediction (HuggingFace)](https://huggingface.co/alpindale/multi-token-prediction) | Meta 官方 MTP 权重: 7B baseline (1T tokens) vs MTP-4 (1T tokens) |
| [DeepSeek-V3 GitHub](https://github.com/deepseek-ai/DeepSeek-V3) | 完整 MTP 模块源码 |
| [DeepSeek-R1 GitHub](https://github.com/deepseek-ai/DeepSeek-R1) | 含 MTP 推理代码 |

## 训练框架支持

| 项目 | 说明 |
|------|------|
| [NVIDIA Megatron-Core MTP](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/multi_token_prediction.html) | 训练框架级 MTP 支持 |
| [verl-project/verl MTP](https://deepwiki.com/verl-project/verl/13.7-multi-token-prediction-(mtp)) | RL 训练框架 MTP 支持 |

## 推理框架支持

| 项目 | 说明 |
|------|------|
| [NVIDIA TensorRT-LLM MTP](https://nvidia.github.io/TensorRT-LLM/) | 推理优化（KV cache 共享、算子融合） |
| [vLLM MTP](https://docs.vllm.ai/) | 推理框架集成 |

## 社区实现

| 仓库 | 说明 |
|------|------|
| [Xiaohao-Liu/Awesome-Multi-Token-Prediction](https://github.com/Xiaohao-Liu/Awesome-Multi-Token-Prediction) | 🔥 论文+工具精选列表（持续更新，强烈推荐） |
| [Mayankpratapsingh022/DeepSeek-from-Scratch](https://github.com/Mayankpratapsingh022/DeepSeek-from-Scratch) | DeepSeek V3 完整实现（含 MLA、MoE、MTP） |

## 学习资源

- [Understanding MTP in DeepSeek-V3](https://medium.com/@bingqian/understanding-multi-token-prediction-mtp-in-deepseek-v3-ed634810c290) — Medium 图解教程
- [AR Model Limits and MTP in DeepSeek-V3](https://pyimagesearch.com/2026/03/30/autoregressive-model-limits-and-multi-token-prediction-in-deepseek-v3/) — PyImageSearch 教程
- [DeepSeek Explained 4: MTP](https://medium.com/data-science-collective/deepseek-explained-4-multi-token-prediction-33f11fe2b868) — DeepSeek 系列教程
