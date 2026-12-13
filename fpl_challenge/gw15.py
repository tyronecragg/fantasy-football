"""GW15 'Value Creators' — midfielders priced at £6.5m or under on 12 Dec 2026 score DOUBLE. One per club.
See cut_price.py. Run `python gw15.py --freeze` on/after 12 Dec to lock that day's prices.
"""
import cut_price

if __name__ == "__main__":
    # current_team / captain: once matches start, your six and captain for live locking.
    cut_price.run(15, "MID", "Value Creators", "12 Dec 2026",
                  confirmed_not_starting=[],
                  confirmed_starting=['Trey Nyoni', 'Julio Enciso'],
                  current_team=['Harvey Barnes'],
                  captain='Harvey Barnes')
