"""Numerically stable scalar binary loss and vector softmax (standard library)."""
import math


def binary_cross_entropy(logit, target):
    if not math.isfinite(logit) or target not in (0, 1):
        raise ValueError('Require a finite logit and a binary target')
    return max(logit, 0.0) - logit * target + math.log1p(math.exp(-abs(logit)))


def softmax(logits):
    values = tuple(logits)
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError('Require a nonempty sequence of finite logits')
    shift = max(values)
    weights = [math.exp(v - shift) for v in values]
    total = math.fsum(weights)
    return [w / total for w in weights]


def main():
    assert math.isclose(binary_cross_entropy(0, 1), math.log(2))
    assert binary_cross_entropy(1000, 0) == 1000
    assert binary_cross_entropy(-1000, 1) == 1000
    assert binary_cross_entropy(1000, 1) == 0
    probs = softmax([1000, 1001, 1002])
    assert math.isclose(sum(probs), 1)
    assert probs == softmax([0, 1, 2])
    assert softmax([-1000, 1000]) == [0, 1]
    for bad in ([], [float('nan')], [float('inf')]):
        try:
            softmax(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid logits accepted')
    print('Stable loss and softmax checks passed.')


if __name__ == '__main__':
    main()
