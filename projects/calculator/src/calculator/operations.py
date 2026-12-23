"""Implement basic arithmetic operations."""


def add(num1: float, num2: float) -> float:
    """Add two numbers.

    Args:
        num1: The first addend.
        num2: The second addend.

    Returns:
        The sum of the two numbers.
    """
    return num1 + num2


def subtract(num1: float, num2: float) -> float:
    """Subtract num2 from num1.

    Args:
        num1: The number to subtract from.
        num2: The amount to subtract.

    Returns:
        The difference num1 - num2.
    """
    return num1 - num2


def multiply(num1: float, num2: float) -> float:
    """Multiply two numbers.

    Args:
        num1: The first factor.
        num2: The second factor.

    Returns:
        The product of the two numbers.
    """
    return num1 * num2


def divide(num1: float, num2: float) -> float:
    """Divide num1 by num2.

    Args:
        num1: The dividend.
        num2: The divisor.

    Returns:
        The quotient of num1 divided by num2.

    Raises:
        ValueError: If num2 is zero.

    """
    if num2 == 0:
        raise ValueError("Cannot divide by zero")

    return num1 / num2


def square(num1: float) -> float:
    """Square a number.

    Args:
        num1: The number to square.

    Returns:
        The square of num1.
    """
    return num1 * num1


def exp(num1: float, num2: float) -> float:
    """Raise num1 to the power of num2.

    Args:
        num1: The base.
        num2: The exponent.

    Returns:
        The result of raising num1 to the power of num2.
    """
    return num1**num2
