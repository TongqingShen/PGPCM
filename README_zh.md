# 物理引导的多年冻土碳模型（PGPCM）

Physics-Guided Permafrost Carbon Model（PGPCM）将神经网络参数化与显式分层碳分解方程结合。神经网络只估计正值分解参数 `k` 和有界温度敏感性 `Q10`；活动层厚度直接决定五层土壤的解冻比例，碳排放与剩余储量由物理方程计算。

本私有仓库对应尚未发表的论文 *Warming, Wetting, and Thawing Compound to Increase Permafrost Carbon Release Risk on the Tibetan Plateau*，用于保存可复现的模型实现。论文发表前，代码仍处于开发和核对阶段。

公开代码包含：

- 两阶段超参数搜索；
- 5 折交叉验证和 OOF 预测；
- 全数据训练和单次推理；
- 历史碳库逐年反算；
- 未来碳排放和碳储量递推；
- 八种驱动固定/变化组合；
- MAT、AP、ALT 主效应与交互效应分解。

仓库不包含真实数据、拟合权重、checkpoint、论文结果或图片。

## 安装

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
pgpcm --help
```

## 常用命令

```bash
pgpcm validate-data --config configs/example_config.yaml
pgpcm tune --config configs/paper_config.yaml
pgpcm train-cv --config configs/paper_config.yaml
pgpcm predict --config configs/example_config.yaml
pgpcm invert-history --config configs/example_config.yaml
pgpcm project-future --config configs/example_config.yaml
pgpcm counterfactual --config configs/example_config.yaml
pgpcm decompose --input outputs/counterfactual/counterfactual_annual.csv
```

运行前请阅读 `docs/data_format.md`。所有文件位置必须由用户在配置中指定，代码不依赖任何固定文件夹。

## 引用与许可

论文尚未发表，目前没有可用的 DOI 和正式引用信息。现阶段不授予软件许可；在仓库公开前，将补充许可证、版本化发布和引用信息。
