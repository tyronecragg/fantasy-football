"""GW14 'Striker Deal' — forwards priced at £6.5m or under on 5 Dec 2026 score DOUBLE. One per club.
See cut_price.py. Run `python gw14.py --freeze` on/after 5 Dec to lock that day's prices.
"""
import cut_price

if __name__ == "__main__":
    # current_team / captain: once matches start, your six and captain for live locking.
    cut_price.run(14, "FWD", "Striker Deal", "5 Dec 2026",
                  confirmed_not_starting=[], confirmed_starting=[], current_team=[], captain=None)
