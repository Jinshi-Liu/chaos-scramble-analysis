# 混沌置乱的循环阶分析

密码学课程实践项目：针对五种经典混沌映射，分析其生成的置乱表的循环结构与安全性。

## 功能

- **五种混沌映射**：Logistic、Tent、Sine、Arnold Cat（阿诺德猫映射）、Chebyshev
- **循环圈分解**：将置换分解为不相交循环圈，计算置换的阶（lcm）
- **平均阶统计**：多种子实验，分析平均阶随置换长度 N 的变化
- **种子敏感性分析**：阶的分布、变异系数、弱种子检测
- **置乱表碰撞检测**：不同种子生成相同置乱表的概率
- **混沌序列均匀性检验**：KS 检验判断序列是否服从均匀分布
- **可视化**：平均阶曲线、循环圈分布图、种子敏感性直方图

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 运行完整分析
python cpy.py

# 自定义参数
python cpy.py --N 256 --seeds 300 --N-values 16 64 256 512 1024 --json results.json

# 运行单元测试
python -m pytest test_cpy.py -v
```

## 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--N` | 100 | Part 1 单例演示的置换长度 |
| `--M` | 1000 | 混沌预迭代轮数 |
| `--seeds` | 200 | 每个 N 的随机种子数 |
| `--sensitivity-seeds` | 500 | 种子敏感性分析的种子数 |
| `--N-values` | 8 16 32 64 128 256 512 1024 | 分析的 N 值列表 |
| `--output-dir` | . | 输出目录 |
| `--json` | 无 | 导出 JSON 结果文件 |

## 输出

运行后生成三张图：

- `chaos_order_analysis.png` — 平均阶 vs N 曲线（含误差带）
- `cycle_length_distribution.png` — 循环圈长度分布
- `seed_sensitivity.png` — 种子敏感性直方图

## 核心结论

| 映射 | 平均阶 (N=1024) | KS 均匀性 |
|------|-----------------|-----------|
| **Logistic** | **2^44.5** | ✗ |
| Arnold Cat | 2^42.2 | **✓ (p=0.80)** |
| Chebyshev | 2^38.4 | ✗ |
| Tent | 2^38.4 | ✗ |
| Sine | 2^38.1 | ✗ |

- **Logistic 阶最高**，追求安全性首选
- **Arnold Cat 唯一通过 KS 均匀性检验**，追求随机性首选
- Sine 映射存在种子收敛问题，不推荐单独使用

## 文件结构

```
├── cpy.py                    # 主程序（五种映射 + 分析 + 绘图）
├── test_cpy.py               # 单元测试（40 个用例）
├── requirements.txt          # Python 依赖
├── report.tex                # 实验报告 LaTeX 源文件
├── report.pdf                # 实验报告 PDF
├── chaos_order_analysis.png  # 平均阶曲线图
├── cycle_length_distribution.png  # 循环圈分布图
└── seed_sensitivity.png      # 种子敏感性图
```

## 依赖

- Python >= 3.10
- NumPy >= 1.24
- Matplotlib >= 3.7
- SciPy >= 1.10
