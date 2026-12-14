def validate_transaction(transaction):
    if not isinstance(transaction, dict):
        return False
    if "type" not in transaction or "coin" not in transaction or "amount" not in transaction:
        return False
    if transaction["type"] not in ["BUY", "SELL"]:
        return False

    if not isinstance(transaction["coin"], str) or not transaction["coin"].strip():
        return False
    
    if isinstance(transaction["amount"], bool) or not isinstance(transaction["amount"], (int, float)) or transaction["amount"] <= 0:
        return False

    return True

def calculate_buy_total(transactions):
    buy_total = 0
    for transaction in transactions:
        is_valid = validate_transaction(transaction)
        if is_valid and transaction['type'].lower() == 'buy':
            buy_total += transaction['amount']
    return buy_total

def calculate_sell_total(transactions):
    sell_total = 0
    for transaction in transactions:
        is_valid = validate_transaction(transaction)
        if transaction['type'].lower() == 'sell' and is_valid:
            sell_total += transaction['amount']
    return sell_total   