from membase.parallel_ask import retryable


def test_rate_limit_is_retryable():
    assert retryable(RuntimeError("Error code: 429 rate limit"))


def test_a_missing_question_is_not_retryable():
    assert not retryable(RuntimeError("no such question"))
