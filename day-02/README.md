# Day 02 --- Python Engineering Foundations

## Learning objectives

Organize Python code into reusable modules and introduce object-oriented
programming.

## Lessons covered

1.  Modules and imports (`import`, `from ... import ...`, aliases).
2.  Project organization and Git/GitHub workflow.
3.  Separating validation, analysis, reporting and application
    entry-point logic.
4.  Classes, objects, attributes, constructors and methods.

## Practical project: Crypto Transaction Analyzer

Refactored the analyzer into separate files, including: - `main.py` ---
application entry point and orchestration. - `validator.py` ---
transaction validation. - `analyzer.py` --- aggregation and net
calculations. - `report.py` --- report generation. - `transaction.py`
--- `Transaction` class. - `transactions.json` --- input data.

The `Transaction` class stores transaction type, coin and amount, and
provides methods such as `display()`, `get_value()`, `is_buy()` and
`is_sell()`.

## Important concepts

-   A module is a Python file that can be imported.
-   A class is a blueprint; an object is an instance of a class.
-   `self` refers to the current object.
-   `__init__()` initializes an object's attributes.
-   `if __name__ == "__main__":` prevents an application from running
    its main workflow merely because another module imports it.
-   Avoid naming variables after built-ins such as `object` or `type`.

## Git workflow

Common commands:

``` bash
git status
git add .
git commit -m "Describe the change"
git push
```

## What I can do now

I can split a small Python application into modules, model transaction
records as objects, and use Git to track project changes.
