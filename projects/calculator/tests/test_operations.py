from calculator import add, divide, exp, multiply, square, subtract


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


def test_exp() -> None:
    assert exp(2, 3) == 8
    assert exp(5, 0) == 1
    assert exp(0, 0) == 1
