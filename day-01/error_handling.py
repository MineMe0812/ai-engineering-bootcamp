try:
    price = float(input("Enter BTC price: "))
    quantity = float(input("Enter BTC quantity: "))

    total = price * quantity

    print(f"Portfolio value: ${total}")

except ValueError:
    print("Please enter valid numbers!")

finally:
    print("Program finished.")