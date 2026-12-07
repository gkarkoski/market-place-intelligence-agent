"""Versioned SQLite schema for the synthetic marketplace."""

MIGRATIONS: tuple[tuple[str, ...], ...] = ((
    """CREATE TABLE categories (
        id TEXT NOT NULL PRIMARY KEY,
        name TEXT NOT NULL UNIQUE CHECK (length(trim(name)) > 0)
    )""",
    """CREATE TABLE product_families (
        id TEXT NOT NULL PRIMARY KEY,
        category_id TEXT NOT NULL REFERENCES categories(id),
        name TEXT NOT NULL CHECK (length(trim(name)) > 0),
        UNIQUE (id, category_id), UNIQUE (category_id, name)
    )""",
    """CREATE TABLE sellers (
        id TEXT NOT NULL PRIMARY KEY,
        created_at INTEGER NOT NULL CHECK (typeof(created_at) = 'integer')
    )""",
    """CREATE TABLE listings (
        id TEXT NOT NULL PRIMARY KEY,
        seller_id TEXT NOT NULL REFERENCES sellers(id),
        category_id TEXT NOT NULL REFERENCES categories(id),
        product_family_id TEXT NOT NULL,
        region TEXT NOT NULL CHECK (length(trim(region)) > 0),
        condition TEXT NOT NULL CHECK (condition IN ('new', 'used')),
        title TEXT NOT NULL CHECK (length(trim(title)) > 0),
        description TEXT,
        price_cents INTEGER NOT NULL CHECK (typeof(price_cents) = 'integer' AND price_cents >= 0),
        photo_count INTEGER NOT NULL CHECK (typeof(photo_count) = 'integer' AND photo_count >= 0),
        published_at INTEGER NOT NULL CHECK (typeof(published_at) = 'integer'),
        FOREIGN KEY (product_family_id, category_id) REFERENCES product_families(id, category_id)
    )""",
    """CREATE TABLE listing_metric_days (
        listing_id TEXT NOT NULL REFERENCES listings(id),
        day_utc TEXT NOT NULL CHECK (date(day_utc) IS day_utc),
        views INTEGER NOT NULL CHECK (typeof(views) = 'integer' AND views >= 0),
        observed_sales INTEGER CHECK (observed_sales IS NULL OR
            (typeof(observed_sales) = 'integer' AND observed_sales >= 0)),
        PRIMARY KEY (listing_id, day_utc)
    ) WITHOUT ROWID""",
    """CREATE TABLE conversations (
        id TEXT NOT NULL PRIMARY KEY,
        listing_id TEXT NOT NULL REFERENCES listings(id),
        buyer_key TEXT NOT NULL CHECK (length(trim(buyer_key)) > 0),
        started_at INTEGER NOT NULL CHECK (typeof(started_at) = 'integer')
    )""",
    """CREATE TABLE messages (
        id TEXT NOT NULL PRIMARY KEY,
        conversation_id TEXT NOT NULL REFERENCES conversations(id),
        sender_role TEXT NOT NULL CHECK (sender_role IN ('buyer', 'seller')),
        sent_at INTEGER NOT NULL CHECK (typeof(sent_at) = 'integer'),
        body TEXT NOT NULL CHECK (length(trim(body)) > 0)
    )""",
    """CREATE TABLE seed_metadata (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        seed INTEGER NOT NULL CHECK (typeof(seed) = 'integer'),
        generator_version INTEGER NOT NULL CHECK (generator_version > 0),
        reference_date TEXT NOT NULL CHECK (date(reference_date) IS reference_date),
        listing_count INTEGER NOT NULL CHECK (listing_count = 1000),
        fingerprint TEXT NOT NULL CHECK (length(fingerprint) = 64)
    )""",
    "CREATE INDEX listings_by_seller ON listings(seller_id, id)",
    "CREATE INDEX listings_by_category ON listings(category_id, id)",
    """CREATE INDEX listings_by_comparable_segment
        ON listings(product_family_id, condition, region, published_at, price_cents)""",
    "CREATE INDEX conversations_by_listing ON conversations(listing_id, started_at)",
    "CREATE INDEX messages_by_conversation ON messages(conversation_id, sender_role, sent_at)",
),)
