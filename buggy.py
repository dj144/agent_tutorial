"""
Paginate a list of items — return the correct slice for a given page number.
"""


def paginate(items, page, page_size=3):
    start = page * page_size
    end = start + page_size
    return items[start:end]


if __name__ == "__main__":
    items = ["a", "b", "c", "d", "e", "f", "g", "h"]

    print("All items:", items)
    print()
    print("Page 1:", paginate(items, page=1))
    print("Page 2:", paginate(items, page=2))
    print("Page 3:", paginate(items, page=3))
