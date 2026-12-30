# 编辑器重载与显卡分配复核

## 1. 结论
反序加载编辑器并保留原显卡分配时，2,952 个测试提议全部复现。改变分配后观察到 9 处不同，均来自 4B 购物编辑器。主结果仍用预先锁定的题面。

## 2. 想回答的问题
一组 LoRA 保存后重新加载，同一题面与同一试做历史能否产生相同的下一个编号？如果不一致，是否存在权重装错的情况？

## 3. 怎么做的
逐个重新加载 26 个编辑器，顺序与原运行不同。直接给定每轮原有输入，不让上一步的重新选择改变下一步历史。第一次复核将所有 4B 分给 GPU 0，8B 轮流分给 GPU 2、3。随后对出现差异的四个模型逐张卡加载，逐参数对比已加载和磁盘 LoRA。最后再用原分配倒序复核全部提议。标准是逐项一致，完整复测结果不随复核改变。

## 4. 结果
[首次复核](../../results/lete/recheck.json)有 9 个不同编号。[四个模型分卡比较](../../results/lete/recheck-devices.json)中，同一批 540 个输入在 GPU 0 至 3 上分别有 9、0、11、11 处与原提议不一致。四个模型均通过逐参数比较。[原卡分配复核](../../results/lete/recheck-original.json)的 2,952 次均一致。原卡分配仍改变了适配器加载顺序。

## 5. 分析
在固定权重和输入时仍能观察到与设备分配相关的差异。部分变化对应最高分并列。不同计算路径导致的数值差异是一种可能，实验没有定位到具体算子。保存锁定的改法与逐次成绩对复算统计很重要。

## 6. 局限和成本
复核范围是已训练的编辑器，未要求长轨迹生成跨设备逐 token 相同。两次全量复核的选择阶段合计约 0.14 卡时，另有四模型定位检查，均未加入主实验预算。没有新增环境试做。

2026 年 12 月 30 日补记。第一次脱离本机数据库复算时，敏感性分析在核对抽样编号时仍调用商品查询。现将编号抽样与商品详情导出分开，增加固定抽样编号的回归测试。首次精简包也缺少旧项目测试依赖的结果文件，正式代码包改为包含全部已提交的公开结果。主测评分和选择未改变。

## 7. 下一步
保留复算所需的提议、原有历史、模型摘要和逐题成绩，明确跨设备限制。

## 8. 文件
[复核](../../tgte/lete_recheck.py)、[逐卡对比](../../tgte/lete_devices.py)。加载 scripts/runtime.sh 后运行下列命令。每次单卡启动，不共享推理实例。

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m tgte.lete_recheck 4b
CUDA_VISIBLE_DEVICES=2 .venv/bin/python -m tgte.lete_recheck 8b 0 2
CUDA_VISIBLE_DEVICES=3 .venv/bin/python -m tgte.lete_recheck 8b 1 2
.venv/bin/python -m tgte.lete_recheck
for n in 0 1 2 3; do
    size=4b
    if ((n>=2)); then size=8b; fi
    CUDA_VISIBLE_DEVICES=$n .venv/bin/python -m tgte.lete_devices
    CUDA_VISIBLE_DEVICES=$n .venv/bin/python -m tgte.lete_recheck "$size" "$((n%2))" 2 --original
done
.venv/bin/python -m tgte.lete_recheck --original
```
