-- SQLite schema for logistics dashboard application
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS Users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('admin','user','viewer'))
);

CREATE TABLE IF NOT EXISTS Shipments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL UNIQUE,
    carrier TEXT,
    origin TEXT,
    destination TEXT,
    eta TEXT,
    cargo_value REAL DEFAULT 0.0,
    current_status TEXT,
    progress_percentage INTEGER CHECK(progress_percentage BETWEEN 0 AND 100) DEFAULT 0
);

CREATE TABLE IF NOT EXISTS ShipmentMilestones (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    shipment_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    location TEXT,
    timestamp TEXT,
    is_completed INTEGER DEFAULT 0,
    FOREIGN KEY (shipment_id) REFERENCES Shipments(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS FinancialMetrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    month TEXT NOT NULL,
    revenue REAL DEFAULT 0.0,
    cost REAL DEFAULT 0.0,
    profit AS (revenue - cost)
);

CREATE TABLE IF NOT EXISTS CategoryRevenue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL,
    revenue_amount REAL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS SupplyChainKPIs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    current_value REAL,
    target_value REAL,
    trend_value REAL
);

CREATE TABLE IF NOT EXISTS RegionalSales (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    region TEXT NOT NULL,
    sales_amount REAL DEFAULT 0.0,
    progress_percentage INTEGER CHECK(progress_percentage BETWEEN 0 AND 100) DEFAULT 0
);

CREATE TABLE IF NOT EXISTS AIRecommendations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    description TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('open','reviewed','applied','dismissed')) DEFAULT 'open',
    link_action TEXT
);

-- Seed data for 2026 (sample records)
INSERT OR IGNORE INTO Users (id, name, email, password_hash, role) VALUES
  (1, 'Admin User', 'admin@example.com', 'fake_hashed_password_admin', 'admin'),
  (2, 'Warehouse Operative', 'ops@example.com', 'fake_hashed_password_ops', 'user');

INSERT OR IGNORE INTO Shipments (id, order_id, carrier, origin, destination, eta, cargo_value, current_status, progress_percentage) VALUES
  (1, 'ORD-2026-0001', 'FastCarrier', 'Los Angeles, CA', 'Chicago, IL', '2026-06-20T14:00:00Z', 12500.00, 'in_transit', 45),
  (2, 'ORD-2026-0002', 'SeaLine', 'Shanghai, CN', 'Long Beach, CA', '2026-06-28T00:00:00Z', 45000.00, 'awaiting_clearance', 20);

INSERT OR IGNORE INTO ShipmentMilestones (id, shipment_id, title, location, timestamp, is_completed) VALUES
  (1, 1, 'Picked Up', 'Los Angeles, CA', '2026-06-18T08:00:00Z', 1),
  (2, 1, 'Customs Check', 'US Customs LA', '2026-06-19T02:00:00Z', 0),
  (3, 2, 'Loaded on Vessel', 'Shanghai Port', '2026-06-10T10:00:00Z', 1);

INSERT OR IGNORE INTO FinancialMetrics (id, month, revenue, cost) VALUES
  (1, '2026-01', 120000.00, 80000.00),
  (2, '2026-02', 135000.00, 85000.00),
  (3, '2026-03', 150000.00, 90000.00),
  (4, '2026-04', 160000.00, 95000.00),
  (5, '2026-05', 170000.00, 98000.00);

INSERT OR IGNORE INTO CategoryRevenue (id, category, revenue_amount) VALUES
  (1, 'Electronics', 350000.00),
  (2, 'Apparel', 175000.00),
  (3, 'Home Goods', 210000.00);

INSERT OR IGNORE INTO SupplyChainKPIs (id, name, current_value, target_value, trend_value) VALUES
  (1, 'On-time Delivery %', 92.5, 95.0, 0.5),
  (2, 'Average Lead Time (days)', 7.2, 5.0, -0.1);

INSERT OR IGNORE INTO RegionalSales (id, region, sales_amount, progress_percentage) VALUES
  (1, 'North America', 520000.00, 65),
  (2, 'EMEA', 310000.00, 40),
  (3, 'APAC', 410000.00, 55);

INSERT OR IGNORE INTO AIRecommendations (id, description, status, link_action) VALUES
  (1, 'Re-route ORD-2026-0002 to faster port handling', 'open', '/logistics?focus=ORD-2026-0002'),
  (2, 'Reduce reorder frequency for SKU-123 to lower carrying cost', 'reviewed', '/inventory?sku=SKU-123');
