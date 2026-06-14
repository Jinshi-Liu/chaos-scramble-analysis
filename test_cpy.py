"""
单元测试：混沌映射置乱表 + 循环结构分析
运行: python -m pytest test_cpy.py -v
"""

import math
import numpy as np
import pytest

from cpy import (
    logistic_map,
    tent_map,
    sine_map,
    arnold_cat_map,
    chebyshev_map,
    generate_scramble_table,
    apply_scramble,
    inverse_scramble,
    find_cycles,
    cycle_analysis,
    avg_order_for_N,
    MAP_PARAMS,
)


# ═══════════════════════════ 混沌映射测试 ═══════════════════════════

class TestChaosMaps:
    """五种混沌映射的基本性质测试。"""

    @pytest.mark.parametrize("map_fn,u", [
        (logistic_map, 3.99),
        (tent_map, 1.99),
        (sine_map, 0.99),
        (arnold_cat_map, 0.0),
        (chebyshev_map, 3.99),
    ])
    def test_output_length(self, map_fn, u):
        """输出序列长度应等于 N。"""
        for N in [8, 16, 100]:
            seq = map_fn(u, 0.5, M=100, N=N)
            assert len(seq) == N

    @pytest.mark.parametrize("map_fn,u", [
        (logistic_map, 3.99),
        (tent_map, 1.99),
        (sine_map, 0.99),
        (arnold_cat_map, 0.0),
        (chebyshev_map, 3.99),
    ])
    def test_output_range(self, map_fn, u):
        """输出值应在 (0, 1) 范围内（混沌映射的不变集）。"""
        seq = map_fn(u, 0.5, M=1000, N=200)
        assert np.all(seq > 0) and np.all(seq < 1)

    @pytest.mark.parametrize("map_fn,u", [
        (logistic_map, 3.99),
        (tent_map, 1.99),
        (arnold_cat_map, 0.0),
        (chebyshev_map, 3.99),
    ])
    def test_different_seeds_give_different_sequences(self, map_fn, u):
        """不同种子应生成不同序列。"""
        seq1 = map_fn(u, 0.3, M=1000, N=50)
        seq2 = map_fn(u, 0.7, M=1000, N=50)
        assert not np.allclose(seq1, seq2)

    def test_sine_map_convergence(self):
        """Sine 映射 u=0.99 的特殊性质：不同种子快速收敛到同一吸引子。
        这是安全性弱点——种子空间被压缩。"""
        seq1 = sine_map(0.99, 0.3, M=1000, N=50)
        seq2 = sine_map(0.99, 0.7, M=1000, N=50)
        # 确认确实收敛到同一序列
        assert np.allclose(seq1, seq2)
        # 但不同 u 值应产生不同序列
        seq3 = sine_map(0.95, 0.3, M=1000, N=50)
        assert not np.allclose(seq1, seq3)

    @pytest.mark.parametrize("map_fn,u", [
        (logistic_map, 3.99),
        (tent_map, 1.99),
        (sine_map, 0.99),
        (arnold_cat_map, 0.0),
        (chebyshev_map, 3.99),
    ])
    def test_pre_iteration_matters(self, map_fn, u):
        """不同预迭代轮数应改变序列（排除退化情况）。"""
        seq1 = map_fn(u, 0.5, M=100, N=20)
        seq2 = map_fn(u, 0.5, M=200, N=20)
        # M 不同，最终序列大概率不同（除非陷入周期）
        # 这里只检查不完全相同即可
        assert not np.allclose(seq1, seq2)


# ════════════════════════ 置乱表生成测试 ═══════════════════════════

class TestScrambleTable:
    """置乱表合法性测试。"""

    def test_is_valid_permutation(self):
        """生成的置乱表应是 0..N-1 的一个排列。"""
        rng = np.random.default_rng(seed=42)
        for N in [8, 16, 64, 256]:
            seq = rng.uniform(0, 1, N)
            table = generate_scramble_table(seq)
            assert sorted(table.tolist()) == list(range(N))

    def test_no_duplicate_indices(self):
        """置乱表中不应有重复索引。"""
        seq = logistic_map(3.99, 0.5, M=1000, N=100)
        table = generate_scramble_table(seq)
        assert len(set(table.tolist())) == len(table)

    def test_identity_for_sorted_input(self):
        """如果输入已排序，置乱表应为恒等置换。"""
        seq = np.arange(10, dtype=float)
        table = generate_scramble_table(seq)
        np.testing.assert_array_equal(table, np.arange(10))

    def test_reverse_for_reversed_input(self):
        """如果输入完全逆序，置乱表应为完全逆置换。"""
        seq = np.arange(10, 0, -1, dtype=float)
        table = generate_scramble_table(seq)
        expected = np.arange(9, -1, -1)
        np.testing.assert_array_equal(table, expected)


# ════════════════════════ 置乱/逆置乱测试 ═══════════════════════════

class TestScrambleApply:
    """置乱和逆置乱的可逆性测试。"""

    def test_scramble_then_inverse_recovers_data(self):
        """置乱后再逆置乱应恢复原始数据。"""
        rng = np.random.default_rng(seed=99)
        for N in [16, 64, 256]:
            data = rng.uniform(0, 100, N)
            seq  = rng.uniform(0, 1, N)
            table = generate_scramble_table(seq)

            scrambled = apply_scramble(data, table)
            recovered = inverse_scramble(scrambled, table)
            np.testing.assert_allclose(recovered, data)

    def test_inverse_then_scramble_recovers_data(self):
        """逆置乱后再置乱也应恢复原始数据。"""
        rng = np.random.default_rng(seed=88)
        N = 64
        data = rng.uniform(0, 100, N)
        seq  = rng.uniform(0, 1, N)
        table = generate_scramble_table(seq)

        inversed = inverse_scramble(data, table)
        recovered = apply_scramble(inversed, table)
        np.testing.assert_allclose(recovered, data)

    def test_scramble_is_permutation(self):
        """置乱输出是输入的一个排列（不改变元素，只改变位置）。"""
        rng = np.random.default_rng(seed=77)
        N = 32
        data = rng.integers(0, 100, N)
        seq  = rng.uniform(0, 1, N)
        table = generate_scramble_table(seq)

        scrambled = apply_scramble(data, table)
        assert sorted(scrambled.tolist()) == sorted(data.tolist())


# ════════════════════════ 循环分解测试 ═══════════════════════════

class TestCycleAnalysis:
    """循环分解正确性测试。"""

    def test_identity_has_n_cycles(self):
        """恒等置换应有 N 个长度为 1 的循环圈。"""
        perm = np.arange(10)
        cycles = find_cycles(perm)
        assert len(cycles) == 10
        assert all(len(c) == 1 for c in cycles)

    def test_cyclic_shift(self):
        """循环移位应只有一个长度为 N 的循环圈。"""
        perm = np.array([1, 2, 3, 4, 0])  # 0→1→2→3→4→0
        cycles = find_cycles(perm)
        assert len(cycles) == 1
        assert len(cycles[0]) == 5

    def test_cycles_cover_all_elements(self):
        """所有循环圈的并集应覆盖 0..N-1。"""
        seq = logistic_map(3.99, 0.5, M=1000, N=50)
        perm = generate_scramble_table(seq)
        cycles = find_cycles(perm)
        all_elements = set()
        for c in cycles:
            all_elements.update(c)
        assert all_elements == set(range(50))

    def test_cycles_are_disjoint(self):
        """循环圈之间不应有交集。"""
        seq = logistic_map(3.99, 0.5, M=1000, N=50)
        perm = generate_scramble_table(seq)
        cycles = find_cycles(perm)
        for i in range(len(cycles)):
            for j in range(i + 1, len(cycles)):
                assert set(cycles[i]).isdisjoint(set(cycles[j]))

    def test_order_of_identity_is_one(self):
        """恒等置换的阶应为 1。"""
        perm = np.arange(10)
        info = cycle_analysis(perm)
        assert info["order"] == 1

    def test_order_of_cyclic_shift(self):
        """N-循环移位的阶应为 N。"""
        perm = np.array([1, 2, 3, 4, 0])
        info = cycle_analysis(perm)
        assert info["order"] == 5

    def test_order_of_swap(self):
        """对换 (0↔1, 2↔3) 的阶应为 2。"""
        perm = np.array([1, 0, 3, 2])
        info = cycle_analysis(perm)
        assert info["order"] == 2

    def test_order_of_complex_perm(self):
        """圈长 (2, 3) 的置换，阶应为 lcm(2,3)=6。"""
        # 0→1→0 (长2), 2→3→4→2 (长3)
        perm = np.array([1, 0, 3, 4, 2])
        info = cycle_analysis(perm)
        assert info["order"] == 6

    def test_length_count_consistency(self):
        """圈长分布的总数应等于循环圈数。"""
        seq = logistic_map(3.99, 0.5, M=1000, N=100)
        perm = generate_scramble_table(seq)
        info = cycle_analysis(perm)
        total_from_count = sum(info["length_count"].values())
        assert total_from_count == len(info["cycles"])

    def test_lengths_sum_to_n(self):
        """所有循环圈长度之和应等于 N。"""
        seq = sine_map(0.99, 0.4, M=1000, N=80)
        perm = generate_scramble_table(seq)
        info = cycle_analysis(perm)
        total_len = sum(len(c) for c in info["cycles"])
        assert total_len == 80


# ════════════════════════ 阶统计测试 ═══════════════════════════

class TestOrderStatistics:
    """平均阶统计的基本性质。"""

    def test_order_is_positive(self):
        """阶始终为正整数。"""
        for name, (fn, u) in MAP_PARAMS.items():
            seq = fn(u, 0.5, M=1000, N=32)
            perm = generate_scramble_table(seq)
            info = cycle_analysis(perm)
            assert info["order"] >= 1

    def test_avg_order_grows_with_N(self):
        """平均阶应随 N 增大而增大。"""
        for name, (fn, u) in MAP_PARAMS.items():
            mean_small, _ = avg_order_for_N(fn, u, N=16, n_seeds=50, M=500)
            mean_large, _ = avg_order_for_N(fn, u, N=64, n_seeds=50, M=500)
            assert mean_large > mean_small

    def test_order_less_than_factorial(self):
        """平均阶不应超过 N!（理论上界）。"""
        N = 20
        factorial_N = math.factorial(N)
        for name, (fn, u) in MAP_PARAMS.items():
            mean, _ = avg_order_for_N(fn, u, N=N, n_seeds=50, M=500)
            assert mean <= factorial_N


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
