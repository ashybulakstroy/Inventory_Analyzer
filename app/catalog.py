"""Conservative matching of document rows against the product catalog."""
from collections import defaultdict

FIELDS = ('name', 'sku', 'barcode')


def key(value):
    return ' '.join(str(value if value is not None else '').split()).upper()


def valid_gtin(value):
    if len(value) not in (8, 12, 13, 14) or not value.isascii() or not value.isdigit():
        return False
    return sum(int(d) * (3 if i % 2 else 1) for i, d in enumerate(reversed(value))) % 10 == 0


class Catalog:
    def __init__(self, connection):
        self.products = {}
        self.index = defaultdict(set)
        for product in connection.execute('SELECT id,name,sku,barcode FROM products'):
            self.add(dict(product))

    def add(self, product):
        pid = product['id']
        self.products[pid] = product
        for field in FIELDS:
            value = key(product[field])
            if value:
                self.index[field, value].add(pid)

    def match(self, row):
        values = {field: key(row.get(field)) for field in FIELDS}
        hits = [self.index.get((field, value)) for field, value in values.items()]
        evidence = [ids for ids in hits if ids]
        if not evidence:
            return 'new', None, {}
        candidates = set.intersection(*evidence)
        if len(evidence) < 2 or len(candidates) != 1:
            return 'review', None, {}
        pid = next(iter(candidates))
        product = self.products[pid]
        changes = {}
        for field, value in values.items():
            target = key(product[field])
            if target == value:
                continue
            if not target:
                return 'review', None, {}
            # A different, checksum-valid barcode may identify a distinct item.
            if field == 'barcode' and value and (valid_gtin(value) or not valid_gtin(target)):
                return 'review', None, {}
            changes[field] = product[field]
        return ('corrected' if changes else 'matched'), pid, changes
