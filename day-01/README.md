# Day 01 --- Python Fundamentals

## Learning objectives

Build a foundation in Python syntax and data structures, using
cryptocurrency transactions as practical examples.

## Lessons covered

1.  Python setup and running scripts.
2.  Variables and data types: `str`, `int`, `float`, `bool`; `type()`,
    arithmetic and `round()`.
3.  Lists and dictionaries; indexing, `.append()`, `.remove()`, `len()`,
    `.keys()`, `.values()` and `.items()`.
4.  Conditions and loops: `if`/`elif`/`else`, `for`, counters and nested
    dictionaries.
5.  Functions: parameters, arguments, return values and local scope.
6.  String methods: `.upper()`, `.lower()`, `.strip()`, `.replace()` and
    f-strings.
7.  Error handling: `try`, `except`, `ValueError` and `KeyError`.
8.  File handling: reading, writing and appending with `open()` and
    `with`.
9.  JSON: `json.load()`, `json.dump()`, `json.loads()` and
    `json.dumps()`.

## Practical exercises

-   Calculated BTC and ETH portfolio values.
-   Processed a list of transaction dictionaries.
-   Aggregated buy and sell amounts by coin.
-   Validated transaction fields and handled invalid input.
-   Read and wrote transaction data in files and JSON.

## Important takeaways

-   Lists are ordered collections accessed by index; dictionaries store
    key-value pairs.
-   `enumerate()` provides an index and item while iterating.
-   Use `elif` for explicit transaction types instead of treating every
    other value as a valid alternative.
-   Floating-point arithmetic can produce small precision artifacts.
    `Decimal` is preferable for exact financial decimal arithmetic.
-   `return` sends a result back to the caller; `print()` only displays
    it.
-   A `bool` is a subclass of `int` in Python, so validation of numeric
    amounts may need to reject booleans explicitly.

## What I can do now

I can write basic Python scripts, process transaction data, use
functions and collections, handle common errors, and read/write JSON
files.
