import math

import pytest
import torch

from crossmismatchbench.metrics import (
    MetricFamily,
    family_results,
    fragility,
    logit_case_stats,
    rollout_stats,
    router_case_stats,
    site_value_stats,
    summarize,
    task_stats,
    topk_case_stats,
)


def test_identical_logits_agree_on_every_family():
    z = torch.randn(6, 50).to(torch.bfloat16)
    s = logit_case_stats(z, z.clone())
    assert s["equal_bits"] == 300 and s["sq_err"] == 0 and s["kl"] == 0
    assert s["top1"] == s["ord5"] == s["set5"] == 6


def test_shared_shift_changes_raw_mse_only():
    # ICLR appendix: z_T = z_R + c gives raw-logit MSE c^2 and zero probability measures
    z = torch.randn(4, 30, dtype=torch.float64)
    s = logit_case_stats(z, z + 0.5)
    assert math.isclose(s["sq_err"] / (4 * 30), 0.25, rel_tol=1e-12)
    assert abs(s["kl"]) < 1e-12 and s["prob_sq_err"] < 1e-24
    assert s["equal_bits"] is None


def test_one_ulp_swap_of_top_two_changes_top1_not_set():
    z = torch.zeros(1, 10, dtype=torch.bfloat16)
    z[0, 3], z[0, 7] = 1.0, 0.9921875  # one bf16 ulp below 1.0
    t = z.clone()
    t[0, 3], t[0, 7] = 0.9921875, 1.0
    s = logit_case_stats(z, t)
    assert s["top1"] == 0 and s["set5"] == 1 and s["ord5"] == 0
    assert s["equal_bits"] == 8


def test_topk_counts_from_recorded_argmax_and_top5():
    ir = torch.tensor([[1, 2, 3, 4, 5], [1, 2, 3, 4, 5]])
    it = torch.tensor([[1, 2, 3, 5, 4], [2, 1, 3, 4, 5]])
    s = topk_case_stats(ir[:, 0], it[:, 0], ir, it)
    assert s == {"positions": 2, "top1": 1, "ord5": 0, "set5": 2}
    # the leading token comes from argmax, not from column 0 of the top-K call
    assert topk_case_stats(torch.tensor([7, 7]), torch.tensor([7, 7]), ir, it)["top1"] == 2


def test_rollout_first_divergence():
    assert rollout_stats([1, 2, 3], [1, 2, 3]) == {"equal": True, "first_divergence": 3, "ref_len": 3, "tgt_len": 3}
    assert rollout_stats([1, 2, 3], [1, 5, 3])["first_divergence"] == 1
    assert not rollout_stats([1, 2], [1, 2, 3])["equal"]


def test_router_stats_use_actual_selections_and_gap():
    rr = torch.tensor([[[3.0, 2.0, 1.0, 0.0]]])
    rt = torch.tensor([[[2.0, 3.0, 1.0, 0.0]]])
    s = router_case_stats(rr, rt, torch.tensor([[[0, 1]]]), torch.tensor([[[1, 0]]]))
    assert s["router_set_equal"] == 1 and s["router_ord_equal"] == 0
    assert s["router_positions"] == 1 and s["router_positions_all_layers_equal"] == 0
    p = torch.softmax(rr.double(), -1).sort(-1, descending=True).values
    assert math.isclose(s["router_gap_min"], float(p[0, 0, 1] - p[0, 0, 2]), rel_tol=1e-12)


def test_summary_pools_and_splits_families():
    z = torch.randn(5, 20).to(torch.bfloat16)
    t = z.clone()
    t[0, 0] = t[0, 0] + 1
    per = {"a": logit_case_stats(z, z), "b": logit_case_stats(z, t)}
    res = summarize(per, rollouts={"a": rollout_stats([1], [1]), "b": rollout_stats([1], [2])}, boot=200)
    assert res["positions"] == 10 and res["equal_bits"] == 199
    assert res["raw_logit_mse_ci95"][0] <= res["raw_logit_mse"] <= res["raw_logit_mse_ci95"][1]
    fams = {f.family for f in family_results(res)}
    assert fams == {MetricFamily.BITWISE, MetricFamily.VALUES, MetricFamily.TOP_K, MetricFamily.TOKENS}


def test_task_flips():
    s = task_stats([True, True, False, False], [True, False, True, False])
    assert (s.reference_correct, s.target_correct, s.flips_lost, s.flips_gained) == (2, 2, 1, 1)


def test_site_values_and_fragility():
    a = torch.randn(3, 4, dtype=torch.bfloat16)
    s = site_value_stats(a, a)
    assert s["equal_bits"] == 12 and s["max_abs"] == 0
    e = torch.tensor([[3, 5], [1, 2]])
    assert site_value_stats(e, torch.tensor([[3, 5], [2, 1]])) == {"elements": 4, "equal_bits": 2, "sq_err": None,
                                                                    "max_abs": None}
    z = torch.tensor([[2.0, 1.0, 0.0]])
    assert float(fragility(z, 0.5)[0]) == 2.0
    with pytest.raises(ValueError):
        fragility(z, 0.0)
