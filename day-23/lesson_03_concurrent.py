import asyncio
import time

async def download_data(name):
    print(f"Starting {name}")
    await asyncio.sleep(2)
    print(f"Finished {name}")

async def main():
    start = time.perf_counter()

    await asyncio.gather(
        download_data("Task 1"),
        download_data("Task 2"),
        download_data("Task 3")
    )

    duration = time.perf_counter() - start
    print(f"Total time: {duration:.2f} seconds")

asyncio.run(main())