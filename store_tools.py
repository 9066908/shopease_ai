"""Store data access and tool functions for the ShopEase AI assistant."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

DATA_PATH = Path(__file__).resolve().parent / "data" / "store_data.json"


def _load_initial_data() -> dict[str, Any]:
    with DATA_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


_BASE_DATA = _load_initial_data()
# In-memory working state so demo actions (cancel/return) persist while server runs
_WORKING_ORDERS: dict[str, dict[str, Any]] = {
    order["order_id"].upper(): copy.deepcopy(order)
    for order in _BASE_DATA["orders"]
}


def reset_working_state() -> None:
    """Restore mock orders to their original state."""
    global _WORKING_ORDERS
    _WORKING_ORDERS = {
        order["order_id"].upper(): copy.deepcopy(order)
        for order in _BASE_DATA["orders"]
    }


def get_catalog_summary() -> dict[str, Any]:
    """Return featured products and sample order IDs for the UI sidebar."""
    return {
        "store_name": _BASE_DATA["store_name"],
        "tagline": _BASE_DATA["tagline"],
        "products_count": len(_BASE_DATA["products"]),
        "orders": [
            {
                "order_id": o["order_id"],
                "status": o["status"],
                "items": o["items"],
                "total": o["total"],
            }
            for o in _WORKING_ORDERS.values()
        ],
        "categories": sorted({p["category"] for p in _BASE_DATA["products"]}),
    }


_SEARCH_SYNONYMS: dict[str, tuple[str, ...]] = {
    "earbuds": ("airbuds", "earphones", "audio", "bluetooth", "tws"),
    "earphones": ("airbuds", "earbuds", "audio", "bluetooth"),
    "headphones": ("headset", "audio", "bluetooth", "ear"),
    "wireless": ("bluetooth", "airbuds", "tws"),
    "audio": ("airbuds", "headphones", "speaker", "bluetooth"),
    "smartwatch": ("watch", "fitness"),
    "watch": ("smartwatch",),
    "sneakers": ("shoes", "running", "footwear"),
    "shoes": ("sneakers", "running"),
    "backpack": ("bag", "laptop"),
    "bag": ("backpack",),
    "bottle": ("flask", "hydrosteel"),
    "webcam": ("camera",),
}


def _expand_tokens(tokens: list[str]) -> list[list[str]]:
    expanded = []
    for tok in tokens:
        alts = [tok, *_SEARCH_SYNONYMS.get(tok, ())]
        expanded.append(alts)
    return expanded


def search_products(
    query: str = "",
    category: str = "",
    max_price: float | None = None,
    in_stock_only: bool = False,
) -> dict[str, Any]:
    """Search the ShopEase product catalog by keyword, category, and max budget."""
    q = (query or "").strip().lower()
    cat = (category or "").strip().lower()

    candidates: list[dict[str, Any]] = []
    for product in _BASE_DATA["products"]:
        if in_stock_only and not product["in_stock"]:
            continue
        if max_price is not None and product["price"] > max_price:
            continue
        if cat and cat not in product["category"].lower():
            continue
        candidates.append(product)

    if not q:
        candidates.sort(key=lambda item: (-item["rating"], item["price"]))
        return {"count": len(candidates), "products": candidates[:8]}

    tokens = [t for t in q.split() if len(t) > 1]
    token_groups = _expand_tokens(tokens)

    scored: list[tuple[int, dict[str, Any]]] = []
    for product in candidates:
        haystack = (
            f"{product['name']} {product.get('brand', '')} {product['category']} "
            f"{product['highlights']} {product['id']}"
        ).lower()
        if q in haystack:
            scored.append((len(token_groups) + 2, product))
            continue
        hits = sum(1 for alts in token_groups if any(alt in haystack for alt in alts))
        if hits > 0:
            scored.append((hits, product))

    scored.sort(key=lambda pair: (-pair[0], -pair[1]["rating"], pair[1]["price"]))
    matches = [item for _, item in scored]
    return {
        "count": len(matches),
        "products": matches[:8],
    }


def track_order(order_id: str) -> dict[str, Any]:
    """Look up order details and current delivery status by Order ID."""
    normalized = (order_id or "").strip().upper()
    order = _WORKING_ORDERS.get(normalized)
    if not order:
        return {
            "found": False,
            "order_id": normalized,
            "message": f"No order found with ID '{normalized}'. Available sample IDs: {', '.join(_WORKING_ORDERS.keys())}.",
        }
    return {"found": True, **order}


def check_return_eligibility(order_id: str) -> dict[str, Any]:
    """Check whether an order is eligible for a return or replacement under the 7-day policy."""
    normalized = (order_id or "").strip().upper()
    order = _WORKING_ORDERS.get(normalized)
    if not order:
        return {
            "found": False,
            "order_id": normalized,
            "message": f"Order '{normalized}' was not found.",
        }

    status = order["status"]
    if status != "Delivered":
        return {
            "found": True,
            "order_id": normalized,
            "eligible": False,
            "status": status,
            "reason": f"Order is currently '{status}'. Returns can only be requested after delivery (or you can cancel before delivery).",
        }

    days = int(order.get("days_since_delivery", 0))
    if days <= 7:
        return {
            "found": True,
            "order_id": normalized,
            "eligible": True,
            "days_since_delivery": days,
            "days_remaining": 7 - days,
            "items": order["items"],
            "refund_amount": order["total"],
            "reason": f"Eligible! Delivered {days} day(s) ago, within the 7-day return window.",
        }

    return {
        "found": True,
        "order_id": normalized,
        "eligible": False,
        "days_since_delivery": days,
        "items": order["items"],
        "reason": f"Return window expired. Delivered {days} days ago (policy limit is 7 days).",
    }


def cancel_order(order_id: str, reason: str = "Customer requested cancellation") -> dict[str, Any]:
    """Cancel an order if it has not yet gone Out for Delivery or been Delivered."""
    normalized = (order_id or "").strip().upper()
    order = _WORKING_ORDERS.get(normalized)
    if not order:
        return {
            "found": False,
            "cancelled": False,
            "order_id": normalized,
            "message": f"Order '{normalized}' was not found.",
        }

    status = order["status"]
    if status in {"Delivered", "Out for Delivery", "Cancelled", "Replacement Initiated"}:
        return {
            "found": True,
            "cancelled": False,
            "order_id": normalized,
            "status": status,
            "reason": f"Cannot cancel because the order status is '{status}'.",
        }

    order["status"] = "Cancelled"
    order["tracking_note"] = f"Cancelled by customer ({reason}). Refund initiated if prepaid."
    return {
        "found": True,
        "cancelled": True,
        "order_id": normalized,
        "status": "Cancelled",
        "refund_amount": order["total"] if order["payment_method"] != "Cash on Delivery" else 0,
        "payment_method": order["payment_method"],
        "message": f"Order {normalized} has been cancelled.",
    }


def find_orders_by_item(item_query: str) -> dict[str, Any]:
    """Find customer orders whose item names match a keyword (e.g., earbuds, fryer, backpack)."""
    q = (item_query or "").strip().lower()
    if not q:
        return {"count": 0, "orders": []}

    tokens = [t for t in q.split() if len(t) > 2]
    matches = []
    for order in _WORKING_ORDERS.values():
        joined = " ".join(order["items"]).lower()
        if q in joined or (tokens and any(tok in joined for tok in tokens)):
            matches.append(order)
    return {"count": len(matches), "orders": matches}


def create_return_request(
    order_id: str,
    reason: str = "Customer requested return",
    refund_preference: str = "original payment method",
) -> dict[str, Any]:
    """Submit a return/refund request for an eligible delivered order."""
    eligibility = check_return_eligibility(order_id)
    if not eligibility.get("found"):
        return {"created": False, **eligibility}
    if not eligibility.get("eligible"):
        return {"created": False, **eligibility}

    normalized = eligibility["order_id"]
    order = _WORKING_ORDERS[normalized]
    ticket_id = f"RET-{normalized.replace('ORD-', '')}"
    order["status"] = "Return Requested"
    order["tracking_note"] = (
        f"Return {ticket_id} scheduled for pickup tomorrow ({reason}). "
        f"Refund of ₹{order['total']:,} to {refund_preference}."
    )
    return {
        "created": True,
        "ticket_id": ticket_id,
        "order_id": normalized,
        "items": order["items"],
        "refund_amount": order["total"],
        "refund_preference": refund_preference,
        "reason": reason,
        "pickup_window": "Tomorrow between 10:00 AM - 6:00 PM",
    }


def get_store_policies(topic: str = "all") -> dict[str, Any]:
    """Retrieve ShopEase policies for shipping, returns, refunds, cancellation, payments, warranty, or offers."""
    key = (topic or "all").strip().lower()
    policies = _BASE_DATA["policies"]
    if key in policies:
        return {"topic": key, "policy": policies[key]}
    return {"topic": "all", "policies": policies}


TOOL_FUNCTIONS = {
    "search_products": search_products,
    "track_order": track_order,
    "find_orders_by_item": find_orders_by_item,
    "check_return_eligibility": check_return_eligibility,
    "create_return_request": create_return_request,
    "cancel_order": cancel_order,
    "get_store_policies": get_store_policies,
}

# Tool declarations following the Gemini Interactions API schema
TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "search_products",
        "description": "Search ShopEase products by keyword, category (Electronics, Fashion, Accessories, Home & Kitchen, Fitness & Lifestyle), or max price in INR.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search keyword such as earbuds, speaker, watch, sneakers, backpack, bottle, lamp, or empty string for all.",
                },
                "category": {
                    "type": "string",
                    "description": "Optional category name: Electronics, Fashion, Accessories, Home & Kitchen, or Fitness & Lifestyle.",
                },
                "max_price": {
                    "type": "number",
                    "description": "Optional maximum price in INR (e.g., 2000).",
                },
                "in_stock_only": {
                    "type": "boolean",
                    "description": "Set true to exclude out-of-stock products.",
                },
            },
        },
    },
    {
        "type": "function",
        "name": "track_order",
        "description": "Look up a customer order status, items, payment method, and delivery ETA by Order ID (e.g., ORD-1002).",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The order ID, such as ORD-1001 or ORD-1002.",
                },
            },
            "required": ["order_id"],
        },
    },
    {
        "type": "function",
        "name": "check_return_eligibility",
        "description": "Check if a delivered order is eligible for return or replacement under the 7-day policy.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The order ID to check for return eligibility.",
                },
            },
            "required": ["order_id"],
        },
    },
    {
        "type": "function",
        "name": "cancel_order",
        "description": "Cancel an active order if it is still Processing or In Transit (cannot cancel Out for Delivery or Delivered orders).",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The order ID to cancel.",
                },
                "reason": {
                    "type": "string",
                    "description": "Short reason for cancellation.",
                },
            },
            "required": ["order_id"],
        },
    },
    {
        "type": "function",
        "name": "find_orders_by_item",
        "description": "Find orders by product or item name (e.g., earbuds, smartwatch, kettle) when the customer does not remember their Order ID.",
        "parameters": {
            "type": "object",
            "properties": {
                "item_query": {
                    "type": "string",
                    "description": "Keyword from the item name, such as earbuds, fryer, sneakers, or backpack.",
                },
            },
            "required": ["item_query"],
        },
    },
    {
        "type": "function",
        "name": "create_return_request",
        "description": "Submit a return and refund request for an eligible delivered order after confirming the reason and refund preference.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The eligible Order ID (e.g., ORD-1001).",
                },
                "reason": {
                    "type": "string",
                    "description": "Reason for return/refund (e.g., damaged item, defective, wrong item, changed mind).",
                },
                "refund_preference": {
                    "type": "string",
                    "description": "Either 'original payment method' or 'ShopEase Wallet'.",
                },
            },
            "required": ["order_id", "reason"],
        },
    },
    {
        "type": "function",
        "name": "get_store_policies",
        "description": "Get official ShopEase policies on shipping, returns, refunds, cancellation, payments, warranty, offers/discounts, or all topics.",
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "enum": ["shipping", "returns", "refunds", "cancellation", "payments", "warranty", "offers", "all"],
                    "description": "Specific policy topic or 'all'.",
                },
            },
        },
    },
]
