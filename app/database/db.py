from pathlib import Path
import json, sqlite3
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'data/output'; OUT.mkdir(parents=True,exist_ok=True)

def ensure_schema(c):
    c.execute('CREATE TABLE IF NOT EXISTS revisions(id INTEGER PRIMARY KEY, source TEXT UNIQUE, digest TEXT UNIQUE, number TEXT, date TEXT, warehouse TEXT, group_name TEXT, rows TEXT)')
    c.execute('''CREATE TABLE IF NOT EXISTS products(
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        name_upper TEXT NOT NULL,
        sku TEXT DEFAULT '',
        barcode TEXT DEFAULT '',
        price TEXT DEFAULT '',
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP
    )''')
    c.execute('CREATE INDEX IF NOT EXISTS idx_products_name_upper ON products(name_upper)')
    c.execute('CREATE INDEX IF NOT EXISTS idx_products_sku ON products(sku)')
    c.execute('CREATE INDEX IF NOT EXISTS idx_products_barcode ON products(barcode)')

def upsert_product(c, row):
    name=str(row.get('name','') or '').strip()
    sku=str(row.get('sku','') or '').strip()
    barcode=str(row.get('barcode','') or '').strip()
    price=str(row.get('price','') if row.get('price') is not None else '').strip()
    name_upper=name.upper()
    if not (name or sku or barcode): return
    clauses=[]; params=[]
    if barcode: clauses.append("barcode<>'' AND barcode=?"); params.append(barcode)
    if sku: clauses.append("sku<>'' AND sku=?"); params.append(sku)
    if name_upper: clauses.append("name_upper=?"); params.append(name_upper)
    found=None
    if clauses:
        found=c.execute('SELECT * FROM products WHERE '+ ' OR '.join(clauses) +' ORDER BY id LIMIT 1', params).fetchone()
    if found:
        c.execute('UPDATE products SET name=?,name_upper=?,sku=?,barcode=?,price=?,updated_at=CURRENT_TIMESTAMP WHERE id=?', (
            found['name'] or name,
            found['name_upper'] or name_upper,
            found['sku'] or sku,
            found['barcode'] or barcode,
            price or found['price'],
            found['id']
        ))
    else:
        c.execute('INSERT INTO products(name,name_upper,sku,barcode,price) VALUES(?,?,?,?,?)', (name,name_upper,sku,barcode,price))

def db():
    c=sqlite3.connect(OUT/'inventory.sqlite3'); c.row_factory=sqlite3.Row
    ensure_schema(c)
    for rev in c.execute('SELECT id, rows FROM revisions').fetchall():
        rows=json.loads(rev['rows'] or '[]')
        changed=False
        for r in rows:
            if 'name_upper' not in r:
                r['name_upper']=str(r.get('name','')).upper(); changed=True
        if changed:
            c.execute('UPDATE revisions SET rows=? WHERE id=?', (json.dumps(rows,ensure_ascii=False), rev['id']))
    if c.execute('SELECT COUNT(*) c FROM products').fetchone()['c']==0:
        for rev in c.execute('SELECT rows FROM revisions').fetchall():
            for r in json.loads(rev['rows'] or '[]'):
                upsert_product(c, r)
    return c
