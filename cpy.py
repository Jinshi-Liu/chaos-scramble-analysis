"""
混沌映射置乱索引表生成 + 置换循环结构分析
═══════════════════════════════════════════

混沌映射:
  · Logistic:      x_{n+1} = μ · x_n · (1 − x_n)
  · Tent:          x_{n+1} = μ·x_n (x<0.5) | μ·(1−x_n) (x≥0.5)
  · Sine:          x_{n+1} = μ · sin(π · x_n)
  · Arnold Cat:    2D 混沌映射, 专为图像置乱设计
  · Chebyshev:     x_{n+1} = cos(5·arccos(x_n)), 遍历性优于 Logistic

功能:
  1. 单例置乱表循环结构详细报告
  2. 多种子统计 → 平均阶 vs N 曲线
  3. 种子敏感性分析（阶的分布、弱种子检测）
  4. 置乱表碰撞检测
  5. 混沌序列均匀性检验（KS 检验）
  6. 循环圈长度分布可视化
"""

import argparse
import json
import math
import os
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ═══════════════════════════ 混沌映射 ════════════════════════════

def logistic_map(u: float, x0: float, M: int = 1000, N: int = 16) -> np.ndarray:
    """Logistic 映射；推荐 u ∈ (3.57, 4], x0 ∈ (0, 1)"""
    x = x0
    for _ in range(M):
        x = u * x * (1 - x)
    seq = np.empty(N)
    for i in range(N):
        x = u * x * (1 - x)
        seq[i] = x
    return seq


def tent_map(u: float, x0: float, M: int = 1000, N: int = 16) -> np.ndarray:
    """Tent 映射；推荐 u ∈ (0, 2], x0 ∈ (0, 1)"""
    x = x0
    for _ in range(M):
        x = u * x if x < 0.5 else u * (1 - x)
    seq = np.empty(N)
    for i in range(N):
        x = u * x if x < 0.5 else u * (1 - x)
        seq[i] = x
    return seq


def sine_map(u: float, x0: float, M: int = 1000, N: int = 16) -> np.ndarray:
    """Sine 映射；推荐 u ∈ (0, 1], x0 ∈ (0, 1)"""
    x = x0
    for _ in range(M):
        x = u * np.sin(np.pi * x)
    seq = np.empty(N)
    for i in range(N):
        x = u * np.sin(np.pi * x)
        seq[i] = x
    return seq


def arnold_cat_map(u: float, x0: float, M: int = 1000, N: int = 16) -> np.ndarray:
    """
    Arnold Cat Map（阿诺德猫映射）—— 2D 混沌映射，专为置乱设计。
    标准形式:
        x_{n+1} = (x_n + y_n) mod 1
        y_{n+1} = (x_n + 2*y_n) mod 1
    参数 u 控制扰动强度（u=0 时为标准猫映射）。
    利用 x 坐标生成 1D 序列。
    """
    x, y = x0, (1 - x0) * 0.7 + 0.15  # 从 x0 派生 y0
    for _ in range(M):
        x_new = (x + y + u * np.sin(np.pi * y)) % 1.0
        y_new = (x + 2 * y + u * np.sin(np.pi * x)) % 1.0
        x, y = x_new, y_new
    seq = np.empty(N)
    for i in range(N):
        x_new = (x + y + u * np.sin(np.pi * y)) % 1.0
        y_new = (x + 2 * y + u * np.sin(np.pi * x)) % 1.0
        x, y = x_new, y_new
        seq[i] = x
    # 确保值在 (0,1) 开区间内（argsort 需要）
    seq = np.clip(seq, 1e-15, 1 - 1e-15)
    return seq


def chebyshev_map(u: float, x0: float, M: int = 1000, N: int = 16) -> np.ndarray:
    """
    Chebyshev 混沌映射 (阶数 k=5):
        x_{n+1} = cos(k · arccos(x_n)),  x ∈ [-1, 1]
    映射到 (0,1):  x → (x+1)/2
    特点：具有精确的不变密度 ρ(x) = 1/(π·sqrt(1-x²))，遍历性优于 Logistic。
    参数 u 控制扰动强度。
    """
    k = 5
    x = x0 * 2 - 1  # 映射到 [-1, 1]
    for _ in range(M):
        x = np.cos(k * np.arccos(np.clip(x, -1, 1)))
        x += u * np.sin(np.pi * (x + 1) / 2) * 0.01  # 小扰动增加随机性
        x = np.clip(x, -1 + 1e-15, 1 - 1e-15)
    seq = np.empty(N)
    for i in range(N):
        x = np.cos(k * np.arccos(np.clip(x, -1, 1)))
        x += u * np.sin(np.pi * (x + 1) / 2) * 0.01
        x = np.clip(x, -1 + 1e-15, 1 - 1e-15)
        seq[i] = (x + 1) / 2  # 映射到 (0,1)
    return seq


# ════════════════════════ 置乱表生成 ══════════════════════════════

def generate_scramble_table(seq: np.ndarray) -> np.ndarray:
    """双重 argsort：seq[i] 的排名即为 table[i]。
    置乱含义：将原第 i 个元素移至输出第 table[i] 位。"""
    return np.argsort(np.argsort(seq))


def apply_scramble(data: np.ndarray, table: np.ndarray) -> np.ndarray:
    """使用置乱表对数据进行置乱。"""
    result = np.empty_like(data)
    for i, j in enumerate(table):
        result[j] = data[i]
    return result


def inverse_scramble(data: np.ndarray, table: np.ndarray) -> np.ndarray:
    """使用置乱表对数据进行逆置乱。"""
    result = np.empty_like(data)
    for i, j in enumerate(table):
        result[i] = data[j]
    return result


# ════════════════════════ 循环结构分析 ════════════════════════════

def find_cycles(perm: np.ndarray) -> List[List[int]]:
    """将置换分解为不相交循环圈。"""
    n = len(perm)
    visited = [False] * n
    cycles = []
    for start in range(n):
        if visited[start]:
            continue
        cycle = []
        cur = start
        while not visited[cur]:
            visited[cur] = True
            cycle.append(cur)
            cur = perm[cur]
        cycles.append(cycle)
    return cycles


def cycle_analysis(perm: np.ndarray) -> Dict:
    """
    返回字典:
      cycles       - 所有循环圈列表
      length_count - Counter: 圈长 → 数量
      order        - 置换的阶 = lcm(所有圈长)
    """
    cycles = find_cycles(perm)
    lengths = [len(c) for c in cycles]
    length_count = Counter(lengths)
    order = 1
    for l in lengths:
        order = math.lcm(order, l)
    return {"cycles": cycles, "length_count": length_count, "order": order}


def print_cycle_report(name: str, perm: np.ndarray):
    """打印单张置乱表的完整循环结构报告。"""
    info = cycle_analysis(perm)
    sep = "─" * 60
    print(f"\n{sep}")
    print(f"  {name}  (N={len(perm)})")
    print(sep)
    print(f"置乱表:  {perm}")
    print(f"\n循环圈分解 (共 {len(info['cycles'])} 个圈):")
    for idx, c in enumerate(info["cycles"]):
        arrow = " → ".join(str(x) for x in c) + f" → {c[0]}"
        print(f"  圈{idx+1:2d} (长度={len(c):3d}): {arrow}")
    print(f"\n圈长分布:")
    for length, cnt in sorted(info["length_count"].items()):
        print(f"  长度 {length:4d}  ×  {cnt:3d} 个")
    print(f"\n置换的阶 ord(σ) = lcm(所有圈长) = {info['order']}")


# ══════════════════ 多种子统计 → 平均阶 ═══════════════════════════

MAP_PARAMS = {
    "Logistic":      (logistic_map,      3.99),
    "Tent":          (tent_map,          1.99),
    "Sine":          (sine_map,          0.99),
    "Arnold Cat":    (arnold_cat_map,    0.0),
    "Chebyshev":     (chebyshev_map,     3.99),
}


def avg_order_for_N(map_fn, u: float, N: int,
                    n_seeds: int = 200, M: int = 1000) -> Tuple[float, float]:
    """随机 n_seeds 个种子，返回置换阶的均值与标准差。"""
    rng = np.random.default_rng(seed=42)
    seeds = rng.uniform(0.01, 0.99, n_seeds)
    orders = []
    for x0 in seeds:
        seq  = map_fn(u, float(x0), M, N)
        perm = generate_scramble_table(seq)
        orders.append(cycle_analysis(perm)["order"])
    orders = np.array(orders, dtype=float)
    return orders.mean(), orders.std()


def orders_for_seeds(map_fn, u: float, N: int,
                     n_seeds: int = 500, M: int = 1000) -> np.ndarray:
    """返回所有种子的阶数组（用于种子敏感性分析）。"""
    rng = np.random.default_rng(seed=123)
    seeds = rng.uniform(0.01, 0.99, n_seeds)
    orders = []
    for x0 in seeds:
        seq  = map_fn(u, float(x0), M, N)
        perm = generate_scramble_table(seq)
        orders.append(cycle_analysis(perm)["order"])
    return np.array(orders, dtype=float)


# ════════════════════════ 种子敏感性分析 ═══════════════════════════

def seed_sensitivity_analysis(map_fn, u: float, N: int,
                               n_seeds: int = 500, M: int = 1000) -> Dict:
    """
    种子敏感性分析：
    - 阶的分布统计（均值、中位数、标准差、变异系数）
    - 弱种子检测（阶低于均值 - 2σ 的种子比例）
    - KS 检验：阶的分布是否近似正态
    """
    orders = orders_for_seeds(map_fn, u, N, n_seeds, M)
    mean_o = float(orders.mean())
    std_o  = float(orders.std())
    median_o = float(np.median(orders))
    cv = std_o / mean_o if mean_o > 0 else 0  # 变异系数

    # 弱种子：阶 < mean - 2σ
    threshold = mean_o - 2 * std_o
    weak_ratio = float((orders < threshold).sum() / len(orders))

    # KS 检验：标准化后与标准正态比较
    if std_o > 0:
        standardized = (orders - mean_o) / std_o
        ks_stat, ks_p = stats.kstest(standardized, 'norm')
    else:
        ks_stat, ks_p = 0.0, 1.0

    return {
        "mean": mean_o,
        "std": std_o,
        "median": median_o,
        "cv": cv,
        "min": float(orders.min()),
        "max": float(orders.max()),
        "weak_ratio": weak_ratio,
        "weak_threshold": threshold,
        "ks_stat": ks_stat,
        "ks_p": ks_p,
        "orders": orders,
    }


# ════════════════════════ 置乱表碰撞检测 ═══════════════════════════

def collision_detection(map_fn, u: float, N: int,
                        n_seeds: int = 1000, M: int = 1000) -> Dict:
    """检测不同种子是否生成相同的置乱表。"""
    rng = np.random.default_rng(seed=999)
    seeds = rng.uniform(0.01, 0.99, n_seeds)
    seen = {}
    collisions = 0
    for x0 in seeds:
        seq  = map_fn(u, float(x0), M, N)
        perm = generate_scramble_table(seq)
        key  = perm.tobytes()
        if key in seen:
            collisions += 1
        else:
            seen[key] = float(x0)
    return {
        "total_seeds": n_seeds,
        "unique_tables": len(seen),
        "collisions": collisions,
        "collision_rate": collisions / n_seeds,
    }


# ════════════════════════ 混沌序列均匀性检验 ═══════════════════════════

def uniformity_test(map_fn, u: float, N: int = 10000,
                    n_seeds: int = 50, M: int = 1000) -> Dict:
    """
    KS 检验：混沌序列是否服从 [0,1] 均匀分布。
    对多个种子的序列合并检验。
    """
    rng = np.random.default_rng(seed=777)
    seeds = rng.uniform(0.01, 0.99, n_seeds)
    all_vals = []
    for x0 in seeds:
        seq = map_fn(u, float(x0), M, N)
        all_vals.extend(seq.tolist())
    all_vals = np.array(all_vals)
    ks_stat, ks_p = stats.kstest(all_vals, 'uniform', args=(0, 1))
    return {
        "n_samples": len(all_vals),
        "ks_stat": ks_stat,
        "ks_p": ks_p,
        "uniform_at_005": ks_p > 0.05,
    }


# ═══════════════════════════ 绘图函数 ══════════════════════════════

def plot_order_vs_N(results: Dict, N_values: List[int], out_path: str):
    """绘制 log2(平均阶) vs N 曲线（含误差带）。"""
    def log2_factorial(n):
        return sum(math.log2(k) for k in range(1, n + 1))

    ref_log2_fact = [log2_factorial(n) for n in N_values]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors  = {"Logistic": "#e74c3c", "Tent": "#2980b9", "Sine": "#27ae60",
               "Arnold Cat": "#8e44ad", "Chebyshev": "#e67e22"}
    markers = {"Logistic": "o",       "Tent": "s",       "Sine": "^",
               "Arnold Cat": "D",     "Chebyshev": "P"}

    for ax_idx, ax in enumerate(axes):
        for name in MAP_PARAMS:
            means = np.array(results[name]["mean"], dtype=float)
            stds  = np.array(results[name]["std"],  dtype=float)

            log2_mean = np.array([math.log2(m) if m >= 1 else 0 for m in means])
            log2_hi = np.array([math.log2(m + s) if m + s >= 1 else 0
                                 for m, s in zip(means, stds)])
            log2_lo = np.array([math.log2(max(m - s, 1)) if m >= 1 else 0
                                 for m, s in zip(means, stds)])

            ax.plot(N_values, log2_mean,
                    label=name, color=colors[name],
                    marker=markers[name], linewidth=1.8, markersize=6)
            if ax_idx == 1:
                ax.fill_between(N_values, log2_lo, log2_hi,
                                color=colors[name], alpha=0.18)

        ax.plot(N_values, ref_log2_fact, "k--", linewidth=1,
                label="log2(N!) 上界", alpha=0.6)

        ax.set_xlabel("N（置换长度）", fontsize=12)
        ax.set_ylabel("等效安全比特数  log2(平均阶)", fontsize=12)
        ax.set_xticks(N_values)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=11)

    axes[0].set_title("三种混沌映射置乱表：log2(平均阶) vs N", fontsize=13)
    axes[1].set_title("同上（含误差带，阴影 = ±1σ 在 log2 域）", fontsize=13)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  图像已保存至: {out_path}")


def plot_cycle_distribution(cycle_data: Dict[str, List[Dict]],
                             N: int, out_path: str):
    """
    绘制循环圈长度分布柱状图（每种映射一个子图）。
    cycle_data: {map_name: [list of length_count Counters]}
    """
    n_maps = len(cycle_data)
    ncols = min(n_maps, 3)
    nrows = (n_maps + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows), sharey=False)
    if n_maps == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    colors = {"Logistic": "#e74c3c", "Tent": "#2980b9", "Sine": "#27ae60",
              "Arnold Cat": "#8e44ad", "Chebyshev": "#e67e22"}

    for ax, (name, counters) in zip(axes, cycle_data.items()):
        # 合并所有种子的圈长分布
        merged = Counter()
        for c in counters:
            merged.update(c)
        if not merged:
            ax.set_title(f"{name} (N={N})")
            continue

        lengths = sorted(merged.keys())
        counts  = [merged[l] for l in lengths]

        ax.bar(lengths, counts, color=colors[name], alpha=0.75, edgecolor="white")
        ax.set_xlabel("循环圈长度", fontsize=11)
        ax.set_ylabel("出现次数", fontsize=11)
        ax.set_title(f"{name} 映射 (N={N})", fontsize=12)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle(f"循环圈长度分布 (N={N}, 200 个种子)", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  图像已保存至: {out_path}")


def plot_seed_distribution(sensitivity_results: Dict[str, Dict],
                            N: int, out_path: str):
    """绘制种子敏感性分析：阶的分布直方图。"""
    n_maps = len(sensitivity_results)
    ncols = min(n_maps, 3)
    nrows = (n_maps + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows))
    if n_maps == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    colors = {"Logistic": "#e74c3c", "Tent": "#2980b9", "Sine": "#27ae60",
              "Arnold Cat": "#8e44ad", "Chebyshev": "#e67e22"}

    for ax, (name, info) in zip(axes, sensitivity_results.items()):
        orders = info["orders"]
        log2_orders = np.array([math.log2(o) if o >= 1 else 0 for o in orders])

        ax.hist(log2_orders, bins=40, color=colors[name], alpha=0.75,
                edgecolor="white", density=True)
        ax.axvline(math.log2(info["mean"]), color="red", linestyle="--",
                   label=f"均值={math.log2(info['mean']):.1f} bits")
        if info["weak_threshold"] > 0:
            ax.axvline(math.log2(info["weak_threshold"]), color="orange",
                       linestyle=":", label=f"弱种子阈值")
        ax.set_xlabel("log2(阶)", fontsize=11)
        ax.set_ylabel("概率密度", fontsize=11)
        ax.set_title(f"{name} (N={N}, CV={info['cv']:.3f})", fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle(f"种子敏感性：阶的分布 (N={N}, 500 个种子)", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  图像已保存至: {out_path}")


# ═══════════════════════════ 主程序 ══════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(
        description="混沌映射置乱表循环阶分析工具")
    parser.add_argument("--N", type=int, default=100,
                        help="Part 1 单例演示的置换长度 (默认 100)")
    parser.add_argument("--M", type=int, default=1000,
                        help="混沌预迭代轮数 (默认 1000)")
    parser.add_argument("--seeds", type=int, default=200,
                        help="Part 2 每个 N 的随机种子数 (默认 200)")
    parser.add_argument("--sensitivity-seeds", type=int, default=500,
                        help="种子敏感性分析的种子数 (默认 500)")
    parser.add_argument("--N-values", type=int, nargs="+",
                        default=[8, 16, 32, 64, 128, 256, 512, 1024],
                        help="Part 2 的 N 值列表")
    parser.add_argument("--output-dir", type=str, default=".",
                        help="输出目录 (默认当前目录)")
    parser.add_argument("--json", type=str, default=None,
                        help="将统计结果导出为 JSON 文件")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    M = args.M
    N_demo = args.N
    N_values = args.N_values
    n_seeds = args.seeds

    # ── Part 1: 单例循环结构详细报告 ──────────────────────────────
    print("=" * 60)
    print("  Part 1: 单例置乱表循环结构详细报告")
    print("=" * 60)

    demo_cases = [
        ("Logistic   映射 (u=3.99, x0=0.50)", logistic_map,   3.99, 0.50, N_demo),
        ("Tent       映射 (u=1.99, x0=0.30)", tent_map,       1.99, 0.30, N_demo),
        ("Sine       映射 (u=0.99, x0=0.40)", sine_map,       0.99, 0.40, N_demo),
        ("Arnold Cat 映射 (u=0.00, x0=0.30)", arnold_cat_map, 0.00, 0.30, N_demo),
        ("Chebyshev  映射 (u=3.99, x0=0.30)", chebyshev_map,  3.99, 0.30, N_demo),
    ]
    for label, fn, u, x0, N in demo_cases:
        seq  = fn(u, x0, M, N)
        perm = generate_scramble_table(seq)
        print_cycle_report(label, perm)

    # ── Part 2: 不同 N、不同种子 → 平均阶统计 ─────────────────────
    print("\n\n" + "=" * 60)
    print("  Part 2: 平均阶 vs N  (每个 N 随机 {} 个种子)".format(n_seeds))
    print("=" * 60)

    results: Dict[str, Dict] = {name: {"mean": [], "std": []} for name in MAP_PARAMS}

    for name, (fn, u) in MAP_PARAMS.items():
        print(f"\n{name} 映射 (u={u}):")
        print(f"  {'N':>6}  {'平均阶':>20}  {'标准差':>20}  {'log2(均值)':>12}")
        print(f"  {'─'*6}  {'─'*20}  {'─'*20}  {'─'*12}")
        for N in N_values:
            print(f"  N={N} 计算中...", end="\r", flush=True)
            mean, std = avg_order_for_N(fn, u, N, n_seeds, M)
            results[name]["mean"].append(mean)
            results[name]["std"].append(std)
            bits = math.log2(mean) if mean >= 1 else 0
            print(f"  {N:>6}  {mean:>20.2f}  {std:>20.2f}  {bits:>12.2f}", flush=True)

    # 绘制平均阶曲线
    img1_path = os.path.join(args.output_dir, "chaos_order_analysis.png")
    plot_order_vs_N(results, N_values, img1_path)

    # ── Part 3: 循环圈长度分布 ────────────────────────────────────
    print("\n\n" + "=" * 60)
    print("  Part 3: 循环圈长度分布 (N=256, 200 个种子)")
    print("=" * 60)

    cycle_N = 256
    cycle_data: Dict[str, List[Dict]] = {}
    rng_cycle = np.random.default_rng(seed=42)

    for name, (fn, u) in MAP_PARAMS.items():
        seeds = rng_cycle.uniform(0.01, 0.99, 200)
        counters = []
        for x0 in seeds:
            seq  = fn(u, float(x0), M, cycle_N)
            perm = generate_scramble_table(seq)
            info = cycle_analysis(perm)
            counters.append(info["length_count"])
        cycle_data[name] = counters
        # 统计平均圈数和平均最大圈长
        avg_cycles = sum(sum(c.values()) for c in counters) / len(counters)
        avg_max_len = max(max(c.keys()) for c in counters)
        print(f"  {name}: 平均圈数={avg_cycles:.1f}, 最大出现圈长={avg_max_len}")

    img2_path = os.path.join(args.output_dir, "cycle_length_distribution.png")
    plot_cycle_distribution(cycle_data, cycle_N, img2_path)

    # ── Part 4: 种子敏感性分析 ────────────────────────────────────
    print("\n\n" + "=" * 60)
    print("  Part 4: 种子敏感性分析 (N=256, {} 个种子)".format(args.sensitivity_seeds))
    print("=" * 60)

    sens_N = 256
    sensitivity_results = {}

    for name, (fn, u) in MAP_PARAMS.items():
        info = seed_sensitivity_analysis(fn, u, sens_N, args.sensitivity_seeds, M)
        sensitivity_results[name] = info
        print(f"\n  【{name}】")
        print(f"    均值={info['mean']:.2e}  中位数={info['median']:.2e}")
        print(f"    标准差={info['std']:.2e}  变异系数 CV={info['cv']:.4f}")
        print(f"    范围=[{info['min']:.0f}, {info['max']:.0f}]")
        print(f"    弱种子比例 (<mean-2σ) = {info['weak_ratio']*100:.2f}%")
        print(f"    KS 检验: stat={info['ks_stat']:.4f}, p={info['ks_p']:.4f}"
              f"  {'正态✓' if info['ks_p'] > 0.05 else '非正态✗'}")

    img3_path = os.path.join(args.output_dir, "seed_sensitivity.png")
    plot_seed_distribution(sensitivity_results, sens_N, img3_path)

    # ── Part 5: 置乱表碰撞检测 ────────────────────────────────────
    print("\n\n" + "=" * 60)
    print("  Part 5: 置乱表碰撞检测 (N=256, 1000 个种子)")
    print("=" * 60)

    collision_N = 256
    for name, (fn, u) in MAP_PARAMS.items():
        col = collision_detection(fn, u, collision_N, 1000, M)
        print(f"\n  【{name}】")
        print(f"    总种子数={col['total_seeds']}, "
              f"唯一置乱表={col['unique_tables']}, "
              f"碰撞数={col['collisions']}")
        print(f"    碰撞率={col['collision_rate']*100:.2f}%")

    # ── Part 6: 混沌序列均匀性检验 ────────────────────────────────
    print("\n\n" + "=" * 60)
    print("  Part 6: 混沌序列均匀性检验 (KS 检验)")
    print("=" * 60)

    for name, (fn, u) in MAP_PARAMS.items():
        uni = uniformity_test(fn, u, N=10000, n_seeds=50, M=M)
        print(f"\n  【{name}】")
        print(f"    样本数={uni['n_samples']}, "
              f"KS stat={uni['ks_stat']:.6f}, p={uni['ks_p']:.6f}")
        verdict = "均匀 ✓" if uni["uniform_at_005"] else "非均匀 ✗"
        print(f"    α=0.05 判定: {verdict}")

    # ── Part 7: 安全性分析摘要 ────────────────────────────────────
    print("\n\n" + "=" * 60)
    print("  Part 7: 安全性分析摘要")
    print("=" * 60)

    for name in MAP_PARAMS:
        means = results[name]["mean"]
        print(f"\n【{name}】")
        for N, m in zip(N_values, means):
            bits = math.log2(m) if m >= 1 else 0
            print(f"  N={N:>4}: 平均阶 ≈ {m:.3e}  ≈ 2^{bits:.1f}")


    # ── JSON 导出 ─────────────────────────────────────────────────
    if args.json:
        export = {
            "params": {"M": M, "n_seeds": n_seeds, "N_values": N_values},
            "avg_order": {},
            "sensitivity": {},
        }
        for name in MAP_PARAMS:
            export["avg_order"][name] = {
                "mean": [float(x) for x in results[name]["mean"]],
                "std":  [float(x) for x in results[name]["std"]],
            }
            if name in sensitivity_results:
                s = sensitivity_results[name]
                export["sensitivity"][name] = {
                    k: v for k, v in s.items() if k != "orders"
                }
        json_path = os.path.join(args.output_dir, args.json)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(export, f, indent=2, ensure_ascii=False)
        print(f"  JSON 结果已导出至: {json_path}")


if __name__ == "__main__":
    main()
