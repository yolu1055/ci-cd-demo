import pytest
from calculator import add, divide, multiply, power, square, subtract


def test_add() -> None:
    assert add(2, 3) == 5


def test_subtract() -> None:
    assert subtract(5, 3) == 2


def test_multiply() -> None:
    assert multiply(3, 4) == 12


def test_divide() -> None:
    assert divide(10, 2) == 5


def test_square() -> None:
    assert square(3) == 9
    assert square(-3) == 9
    assert square(0) == 0


@pytest.mark.parametrize(
    ("base", "exponent", "expected"),
    [
        (2, 3, 8),
        (5, 0, 1),
        (0, 0, 1),
        (2, -2, 0.25),
        (-2, 3, -8),
        (-2, 2, 4),
        (0, 3, 0),
        (4, 0.5, 2),
    ],
)
def test_power(base: float, exponent: float, expected: float) -> None:
    result = power(base=base, exponent=exponent)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(("base", "exponent"), [(0, -1), (-4, 0.5)])
def test_power_invalid_input(base: float, exponent: float) -> None:
    with pytest.raises(ValueError):
        power(base, exponent)


def test_power_overflow() -> None:
    with pytest.raises(OverflowError):
        power(10.0, 400)
