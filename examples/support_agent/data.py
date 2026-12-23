"""World data for the demo support agent: an order database and a policy
knowledge base. Generated deterministically so datasets are reproducible."""
from __future__ import annotations

import random
from datetime import date, timedelta

KB = [
    {"id": "KB-01", "title": "Return window", "keywords": ["return", "send back", "returns"],
     "answer": "Items can be returned within 30 days of delivery for a full refund.",
     "facts": ["30 days"], "wrong": "Items can be returned within 14 days of purchase."},
    {"id": "KB-02", "title": "Refund timing", "keywords": ["refund", "money back", "reimburse"],
     "answer": "Refunds go to the original payment method within 5 business days of us "
               "receiving the return.",
     "facts": ["5 business days"], "wrong": "Refunds usually take about 2 weeks."},
    {"id": "KB-03", "title": "Shipping times", "keywords": ["shipping", "delivery time", "how long",
                                                           "express"],
     "answer": "Standard shipping takes 3-5 business days and express takes 1-2 business days.",
     "facts": ["3-5 business days"], "wrong": "Standard shipping takes about a week."},
    {"id": "KB-04", "title": "International orders",
     "keywords": ["international", "abroad", "overseas", "duties", "other countries"],
     "answer": "We ship to 40 countries; international orders take 7-14 business days and "
               "duties are paid by the customer.",
     "facts": ["7-14 business days"], "wrong": "International orders arrive in 3-5 days with "
                                               "duties included."},
    {"id": "KB-05", "title": "Cancellations", "keywords": ["cancel", "cancellation"],
     "answer": "Orders can be cancelled free of charge until they ship.",
     "facts": [["until they ship", "until it ships", "before it ships"]],
     "wrong": "Orders can be cancelled within 24 hours for a small fee."},
    {"id": "KB-06", "title": "Damaged items", "keywords": ["damaged", "broken", "arrived broken",
                                                          "cracked"],
     "answer": "Damaged items are replaced at no cost if reported within 48 hours with a photo.",
     "facts": ["48 hours"], "wrong": "Damaged items can be reported any time for store credit."},
    {"id": "KB-07", "title": "Password reset", "keywords": ["password", "log in", "login",
                                                           "sign in", "locked out"],
     "answer": "Reset your password from the Sign in page with 'Forgot password'; the link "
               "expires after 1 hour.",
     "facts": [["1 hour", "one hour"]], "wrong": "Contact support and we will email you a new "
                                                 "password within a day."},
    {"id": "KB-08", "title": "Warranty", "keywords": ["warranty", "guarantee", "stopped working"],
     "answer": "Electronics carry a 1-year limited warranty from the delivery date.",
     "facts": [["1-year", "one-year", "1 year"]], "wrong": "Electronics carry a 90-day warranty."},
    {"id": "KB-09", "title": "Price match", "keywords": ["price match", "cheaper", "lower price"],
     "answer": "We match prices from authorised retailers within 14 days of purchase.",
     "facts": ["14 days"], "wrong": "We do not offer price matching."},
    {"id": "KB-10", "title": "Gift cards", "keywords": ["gift card", "gift cards", "voucher"],
     "answer": "Gift cards never expire and cannot be exchanged for cash.",
     "facts": [["never expire", "do not expire", "don't expire"]],
     "wrong": "Gift cards expire after 12 months."},
]
KB_BY_ID = {d["id"]: d for d in KB}

STATUSES = ["processing", "shipped", "delivered", "cancelled", "delayed"]
CARRIERS = ["UPS", "FedEx", "DHL"]


def _build_orders(n: int = 80, seed: int = 7) -> dict[str, dict]:
    rng = random.Random(seed)
    start = date(2026, 12, 1)
    orders = {}
    for i in range(n):
        oid = f"A-{10001 + i * 37}"
        status = STATUSES[i % len(STATUSES)] if i < 10 else rng.choice(STATUSES)
        placed = start + timedelta(days=rng.randint(0, 20))
        o = {"order_id": oid, "status": status, "placed": placed.isoformat(),
             "items": rng.randint(1, 4)}
        if status in ("shipped", "delayed"):
            o["carrier"] = rng.choice(CARRIERS)
            o["eta"] = (placed + timedelta(days=rng.randint(3, 9))).strftime("%b %d").replace(" 0", " ")
        if status == "delivered":
            o["delivered"] = (placed + timedelta(days=rng.randint(2, 6))).strftime("%b %d").replace(" 0", " ")
        orders[oid] = o
    return orders


ORDERS = _build_orders()


def describe_order(o: dict) -> str:
    """Canonical sentence for an order's state (used by answers and references)."""
    oid, s = o["order_id"], o["status"]
    if s == "shipped":
        return f"Order {oid} has shipped with {o['carrier']} and should arrive by {o['eta']}."
    if s == "delayed":
        return f"Order {oid} is delayed; {o['carrier']} now expects delivery by {o['eta']}."
    if s == "delivered":
        return f"Order {oid} was delivered on {o['delivered']}."
    if s == "cancelled":
        return f"Order {oid} was cancelled and has not been charged."
    return f"Order {oid} is still processing and has not shipped yet."


def order_facts(o: dict) -> list:
    s = o["status"]
    facts: list = [s if s != "processing" else ["processing", "not shipped"]]
    if s in ("shipped", "delayed"):
        facts.append(o["eta"])
    if s == "delivered":
        facts.append(o["delivered"])
    return facts
