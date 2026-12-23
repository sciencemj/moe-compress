import mlx.core as mx

from moe_compress.metrics import gsm8k_answer, kl_top1


def test_kl_self_zero_and_positive():
    mx.random.seed(0)
    a, b = mx.random.normal((2, 5, 11)), mx.random.normal((2, 5, 11))
    v = mx.array([[True] * 5, [True] * 3 + [False] * 2])
    kl, agree, n = kl_top1(a, a, v)
    assert abs(kl) < 1e-5 and agree == n == 8
    assert kl_top1(a, b, v)[0] > 0


def test_gsm8k_answer():
    assert gsm8k_answer("so 3+4=7\n#### 1,234") == "1234"
    assert gsm8k_answer("The answer is 18.") == "18"
    assert gsm8k_answer("costs $5.0 total, then -3") == "-3"
    assert gsm8k_answer("x = 2.50") == "2.5"
    assert gsm8k_answer("#### $12.00") == "12"
    assert gsm8k_answer("#### $1,200.00") == "1200"
    assert gsm8k_answer("#### -$15") == "-15"
    assert gsm8k_answer("#### .5") == "0.5"
    assert gsm8k_answer("#### -") is None or gsm8k_answer("#### -") != "-"
    assert gsm8k_answer("#### 0.00") == "0"
    assert gsm8k_answer("no number") is None


def test_gsm8k_answer_cut_at_the_token_limit():
    repeat = "so 250\n#### 250\n\nAgain:\n#### 25"
    assert gsm8k_answer(repeat) == "25" and gsm8k_answer(repeat, cut=True) == "250"
    # wrong 2500, cut to the gold 250: no longer counted as right
    assert gsm8k_answer("total 2500\n#### 2500\n#### 250", cut=True) == "2500"
    assert gsm8k_answer("total 2500\n#### 250", cut=True) == "2500"
    assert gsm8k_answer("it costs $90,", cut=True) is None and gsm8k_answer("x is 3.\n#### -$1,2", cut=True) == "3"
    assert gsm8k_answer("#### 18\nThe end", cut=True) == "18" == gsm8k_answer("#### 18\n", cut=True)  # not touching the end


def test_gsm8k_answer_needs_a_number_on_the_hash_line():
    assert gsm8k_answer("#### 135\n\nend with '#### <number>'.\n\n### Instruction 1:\nTom has 7") == "135"
    assert gsm8k_answer("so it is 42\n#### <number>") == "42"
    assert gsm8k_answer("#### 290 at first\n#### 490\nDone in 3 steps.") == "490"
    assert gsm8k_answer("####\n42") == "42"


def test_strip_calc_and_gold():
    from moe_compress.data import gold_answer, strip_calc

    a = "She sold 48/2 = <<48/2=24>>24 clips.\nTotal 48+24 = <<48+24=72>>72.\n#### 1,072"
    assert strip_calc(a) == "She sold 48/2 = 24 clips.\nTotal 48+24 = 72.\n#### 1,072"
    assert gold_answer(a) == "1072"
    assert gsm8k_answer(strip_calc(a)) == gold_answer(a)
    assert gsm8k_answer("first 5 then 7\n#### 12 apples, not 99") == "12"


def test_kl_direction_closed_form():
    import math

    p, q = [0.9, 0.1], [0.5, 0.5]
    a = mx.log(mx.array([[p]]))
    b = mx.log(mx.array([[q]]))
    kl, _agree, n = kl_top1(a, b, mx.array([[True]]))
    fwd = sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))  # KL(ref || new) = 0.368
    rev = sum(qi * math.log(qi / pi) for pi, qi in zip(p, q))  # 0.511, must NOT match
    assert abs(kl - fwd) < 1e-5 and abs(kl - rev) > 0.1 and n == 1


def test_kl_ignores_invalid_positions_even_with_inf():
    a = mx.array([[[0.0, 1.0], [float("inf"), 0.0]]])
    b = mx.array([[[1.0, 0.0], [0.0, float("-inf")]]])
    kl, agree, n = kl_top1(a, b, mx.array([[True, False]]))
    assert math_finite(kl) and n == 1 and agree == 0


def test_kl_ref_minus_inf_logit_no_nan():
    a = mx.array([[[0.0, float("-inf")]]])
    b = mx.array([[[0.0, 0.0]]])
    kl, _, _ = kl_top1(a, b, mx.array([[True]]))
    assert abs(kl - __import__("math").log(2)) < 1e-5


def math_finite(x):
    import math

    return math.isfinite(x)


def test_batches_answer_only_valid():
    from moe_compress.data import batches

    seqs = [[1, 2, 3, 4, 5], [6, 7, 8]]
    (toks, valid), = batches(seqs, 2, pad_id=0, prompt_lens=[3, 1])
    # sorted by length: [6,7,8] first. logits[t] predicts t+1, so answers start at prompt_len - 1
    assert toks.tolist() == [[6, 7, 8, 0, 0], [1, 2, 3, 4, 5]]
    assert valid.tolist() == [[True, True, True, False, False], [False, False, True, True, True]]


def test_answer_agreement():
    from moe_compress.metrics import answer_agreement

    assert answer_agreement(["1", None, "3", "4"], ["1", None, "2", None]) == 0.5


def test_teacher_forced_kl_zero_without_pruning_positive_with():
    import numpy as np
    from conftest import CONFIG, make_model

    from moe_compress.metrics import teacher_forced_kl

    m = make_model(True)
    seqs, plens = [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10]], [3, 2]
    E, L = CONFIG["num_experts"], CONFIG["num_hidden_layers"]
    r0 = teacher_forced_kl(m, seqs, plens, np.ones((L, E), dtype=bool))
    assert abs(r0["kl"]) < 1e-6 and r0["top1"] == 1 and r0["tokens"] == 4 + 3
    keep = np.ones((L, E), dtype=bool)
    keep[:, :4] = False
    assert teacher_forced_kl(m, seqs, plens, keep)["kl"] > 0
