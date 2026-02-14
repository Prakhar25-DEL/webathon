import random

def second_price_auction(my_bid):

    # Simulate competitor bid
    competitor_bid = random.uniform(0, my_bid * 1.5)

    if my_bid > competitor_bid:
        return True, competitor_bid
    return False, 0.0