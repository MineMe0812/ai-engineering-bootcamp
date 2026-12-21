import asyncio

async def download_data():
    print("Downloading...")
    await asyncio.sleep(2)
    print("Download complete")

asyncio.run(download_data())