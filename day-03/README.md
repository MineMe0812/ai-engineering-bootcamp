# Day 03 --- Advanced Python Engineering

## Learning objectives

Write more expressive Python, improve code clarity, and connect an
application to an external API.

## Lessons covered

1.  List comprehensions.
2.  Lambda functions and sorting with `sorted()`.
3.  Type hints for parameters and return values.
4.  Decorators, wrappers, `*args`, `**kwargs` and `functools.wraps`.
5.  HTTP requests and external APIs.
6.  Integrating live cryptocurrency prices into the analyzer.

## Practical work

-   Filtered and transformed transaction lists with comprehensions.
-   Sorted transactions by amount and coin, including multi-field sort
    keys.
-   Added type hints to functions.
-   Built a logging decorator and expanded it to accept arbitrary
    positional and keyword arguments.
-   Called the CoinGecko simple price endpoint with `requests`.
-   Added timeout, connection, HTTP and JSON error handling.
-   Built a reusable API client that accepts coin IDs and returns USD
    prices.
-   Integrated price information into the transaction report.

## Important concepts

-   `sorted()` returns a new sorted list; `.sort()` modifies a list in
    place.
-   A lambda is a small anonymous function, often used as a sort key.
-   Type hints document expected types but do not enforce runtime
    validation by themselves.
-   A decorator wraps a function to add behavior without changing the
    original function body.
-   An HTTP 200 response does not guarantee that the expected JSON field
    exists; validate response content too.
-   Use timeouts for network requests and handle expected request
    failures.

## What I can do now

I can write comprehensions, sort structured data, add type hints and
decorators, and consume a REST API with basic error handling.
