import requests

url = "https://api.coingecko.com/api/v3/simple/price?ids=bitcoin,ethereum&vs_currencies=usd"

try:
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    data = response.json()
    bitcoin_data = data.get("bitcoin")
    if bitcoin_data is None:
        print("Ethereum data is missing!")
    else:
        bitcoin_price = bitcoin_data.get("usd")

    ethereum_data = data.get("ethereum")
    if ethereum_data is None:
        print("Ethereum data is missing!")
    else:
        ethereum_price = ethereum_data.get("usd")

    print(f"Bitcoin price: ${bitcoin_price}")
    print(f"Ethereum price: ${ethereum_price}")

except requests.exceptions.Timeout:
    print("Request timed out!")

except requests.exceptions.ConnectionError:
    print("Connection failed!")

except requests.exceptions.HTTPError:
    print("HTTP error occurred!")

except requests.exceptions.JSONDecodeError:
    print("Invalid JSON response!")