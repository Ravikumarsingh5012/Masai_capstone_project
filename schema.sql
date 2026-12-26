-- Enable Foreign Key constraints in SQLite
PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS tickets;
DROP TABLE IF EXISTS monthly_usage;
DROP TABLE IF EXISTS subscribers;
DROP TABLE IF EXISTS plans;
DROP TABLE IF EXISTS agents;

CREATE TABLE plans (
    plan_id TEXT PRIMARY KEY,
    plan_name TEXT UNIQUE NOT NULL,
    line TEXT CHECK(line IN ('mobile', 'broadband')) NOT NULL,
    monthly_price_inr INTEGER NOT NULL,
    data_cap_gb INTEGER NOT NULL
);

CREATE TABLE subscribers (
    subscriber_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    phone TEXT UNIQUE NOT NULL,
    city TEXT NOT NULL,
    country TEXT DEFAULT 'India' NOT NULL,
    plan_id TEXT NOT NULL,
    contract TEXT CHECK(contract IN ('month-to-month', 'one-year', 'two-year')) NOT NULL,
    tenure_months INTEGER NOT NULL,
    monthly_charges_inr REAL NOT NULL,
    support_calls_30d INTEGER DEFAULT 0 NOT NULL,
    autopay INTEGER CHECK(autopay IN (0, 1)) NOT NULL,
    signup_date TEXT, -- nullable
    cancellation_reason TEXT, -- nullable
    retention_offer_declined INTEGER CHECK(retention_offer_declined IN (0, 1)) NOT NULL,
    churned INTEGER CHECK(churned IN (0, 1)) NOT NULL,
    FOREIGN KEY (plan_id) REFERENCES plans(plan_id)
);

CREATE TABLE monthly_usage (
    subscriber_id TEXT NOT NULL,
    month TEXT NOT NULL,
    data_gb REAL NOT NULL,
    PRIMARY KEY (subscriber_id, month),
    FOREIGN KEY (subscriber_id) REFERENCES subscribers(subscriber_id) ON DELETE CASCADE
);

CREATE TABLE agents (
    agent_id TEXT PRIMARY KEY,
    agent_name TEXT NOT NULL,
    city TEXT NOT NULL,
    hours_before REAL NOT NULL,
    hours_after REAL NOT NULL
);

CREATE TABLE tickets (
    ticket_id TEXT PRIMARY KEY,
    subscriber_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    category TEXT NOT NULL,
    channel TEXT NOT NULL,
    priority TEXT NOT NULL,
    city TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    resolution_hours REAL, -- nullable
    text TEXT NOT NULL,
    FOREIGN KEY (subscriber_id) REFERENCES subscribers(subscriber_id) ON DELETE CASCADE,
    FOREIGN KEY (agent_id) REFERENCES agents(agent_id)
);
