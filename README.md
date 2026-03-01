# Hierarchical Survival Analysis

Code for: A Hierarchical Approach to Multievent Survival Analysis (AAAI 2021)

## Please cite as follows
@inproceedings{tjandra2021hierarchical,\
  title={A hierarchical approach to multi-event survival analysis},\
  author={Tjandra, Donna and He, Yifei and Wiens, Jenna},\
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},\
  volume={35},\
  number={1},\
  pages={591--599},\
  year={2021}\
}

## 仓库分析（问题答复）

1. **项目如何实现生存分析，核心方法是什么？**  
   - 该项目将生存分析建模为**多事件、多时间桶的离散时间生存概率预测**，模型输出各事件在不同时间桶发生的概率，再由 `Source code/util.py` 中 `get_surv_curves` 将其转成生存曲线（按 `S(t)=1-\sum_{k≤t}p(k)` 计算，即对截至时间 `t` 的累计发生概率取补）。  
   - 核心方法是论文对应的分层方法（`Source code/hierarch.py`）：`hierarch_proposed` 使用共享主干 + 事件子网络，并在不同粒度时间尺度上进行分层预测；训练使用删失数据对应的似然损失（`util.py` 中 `get_uncensored_loss` / `get_censored_loss`，由 `hierarch_loss` 调用）。

2. **有没有使用深度学习技术？**  
   - **有。** 项目基于 PyTorch（`torch`, `torch.nn`）实现神经网络，核心结构是多层全连接网络（`nn.Linear` + `ReLU` + `Softmax`），优化器使用 Adam（`util.py` 中 `train_network`）。  
   - 除分层模型外，还提供 direct 基线（`Source code/direct.py`），并包含 `dh` 选项（DeepHit 风格输出）。

3. **使用了哪些评估指标，评估如何实现？**  
   - 全局指标（`Source code/util.py`）：  
     - `get_basic_c`：时间依赖 C-index（结果键：`"C index"`）  
     - `get_proposed_metric`：论文提出的一致性指标（结果键：`"Proposed"`）  
   - 局部指标：  
     - `get_local_eval(..., 'proposed')`（结果键：`"Local proposed"`）  
   - 汇总逻辑在 `eval_overall`，训练中用于验证集 early stopping 相关判断；测试阶段通过 `bootstrap_results` 做 bootstrap 重采样并输出百分位数分位点（2.5%/50%/97.5%）。
