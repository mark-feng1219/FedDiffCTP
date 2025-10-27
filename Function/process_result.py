def aggregate_experiment_results(exp_results):
    """
    作用：聚合所有实验结果
    输入：XXX
    输出：XXX
    """
    agg_exp_res = {}
    for key in exp_results[0]:
        agg_exp_res[key] = 0
        for res in exp_results:
            agg_exp_res[key] += res[key]
        agg_exp_res[key] = agg_exp_res[key] / len(exp_results)
    return agg_exp_res
