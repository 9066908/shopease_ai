"""Gemini AI conversation engine with function calling and conversational demo fallback."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from dotenv import load_dotenv

from store_tools import TOOL_DECLARATIONS, TOOL_FUNCTIONS

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"

SYSTEM_INSTRUCTION = """You are ShopEase AI, a friendly, intelligent, and conversational customer support and shopping assistant for ShopEase (an online retail store in India).

Guidelines:
- Always use the provided tools to look up products, track orders, find orders by item name, check return eligibility, create return/refund requests, cancel orders, or fetch store policies. Never invent product prices, stock statuses, or order details.
- Call `search_products` at most once or twice per turn (use broad terms or empty query if needed) and present the returned products immediately.
- Ask logical follow-up questions instead of dumping static policies when a customer needs help:
  * If they say "I need a refund" or "I want to return an item" without an Order ID, briefly mention the 7-day return / 3-5 day refund policy and ask which Order ID or item name it is for, the reason (damaged, wrong item, defective, changed mind), and whether they prefer refund to original payment method or instant ShopEase Wallet credit before calling `create_return_request`.
  * If they want to cancel an order without giving an Order ID or item, ask which order/item and the reason.
  * If they ask for broad product suggestions (e.g., "suggest a gift" or "need headphones"), show top options and ask about their budget or preferred features.
- Format prices clearly in Indian Rupees (₹), e.g., ₹1,999.
- Keep responses concise, helpful, and structured with short bullet points.
"""

# Maps session_id -> last Gemini interaction ID for multi-turn state
_SESSION_INTERACTIONS: dict[str, str] = {}

# Maps session_id -> pending conversational state for demo fallback mode
_DEMO_STATE: dict[str, dict[str, Any]] = {}

# Friendly labels for UI tool badges
TOOL_LABELS = {
    "search_products": "Searched Catalog",
    "track_order": "Tracked Order",
    "find_orders_by_item": "Matched Order by Item",
    "check_return_eligibility": "Checked Return Policy",
    "create_return_request": "Submitted Return Request",
    "cancel_order": "Processed Cancellation",
    "get_store_policies": "Checked Store Policy",
}


def get_configured_api_key(override_key: str | None = None) -> str:
    """Return an explicitly provided API key or the environment GEMINI_API_KEY."""
    if override_key and override_key.strip():
        return override_key.strip()
    return os.getenv("GEMINI_API_KEY", "").strip()


def reset_session(session_id: str) -> None:
    """Clear stored Gemini interaction history and demo state for a chat session."""
    _SESSION_INTERACTIONS.pop(session_id, None)
    _DEMO_STATE.pop(session_id, None)


def _format_tool_badge(name: str, args: dict[str, Any] | None) -> str:
    label = TOOL_LABELS.get(name, name)
    if args and args.get("order_id"):
        return f"{label} ({str(args['order_id']).upper()})"
    if args and args.get("query"):
        return f"{label}: \"{args['query']}\""
    if args and args.get("item_query"):
        return f"{label}: \"{args['item_query']}\""
    return label


def _execute_tool(name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
    fn = TOOL_FUNCTIONS.get(name)
    if not fn:
        return {"error": f"Unknown tool '{name}'"}
    try:
        return fn(**(arguments or {}))
    except Exception as exc:  # pragma: no cover - defensive guard
        return {"error": f"Tool execution error: {exc}"}


def _run_gemini_chat(
    session_id: str,
    user_message: str,
    api_key: str,
) -> dict[str, Any]:
    from google import genai

    client = genai.Client(api_key=api_key, http_options={"timeout": 30_000})
    prev_id = _SESSION_INTERACTIONS.get(session_id)

    kwargs: dict[str, Any] = {
        "model": MODEL_NAME,
        "input": user_message,
        "system_instruction": SYSTEM_INSTRUCTION,
        "tools": TOOL_DECLARATIONS,
    }
    if prev_id:
        kwargs["previous_interaction_id"] = prev_id

    interaction = client.interactions.create(**kwargs)
    tools_used: list[str] = []

    for _ in range(5):
        steps = getattr(interaction, "steps", None) or []
        fc_steps = [s for s in steps if getattr(s, "type", None) == "function_call"]
        if not fc_steps:
            break

        tool_results = []
        for fc_step in fc_steps:
            args = getattr(fc_step, "arguments", None) or {}
            result = _execute_tool(fc_step.name, args)
            tools_used.append(_format_tool_badge(fc_step.name, args))
            tool_results.append(
                {
                    "type": "function_result",
                    "name": fc_step.name,
                    "call_id": fc_step.id,
                    "result": [{"type": "text", "text": json.dumps(result)}],
                }
            )

        interaction = client.interactions.create(
            model=MODEL_NAME,
            input=tool_results,
            system_instruction=SYSTEM_INSTRUCTION,
            tools=TOOL_DECLARATIONS,
            previous_interaction_id=interaction.id,
        )

    _SESSION_INTERACTIONS[session_id] = interaction.id
    reply_text = getattr(interaction, "output_text", None) or (
        "I checked our system, let me know if you need more details!"
    )

    return {
        "reply": reply_text,
        "tools_used": tools_used,
        "mode": "gemini",
        "model": MODEL_NAME,
    }


def _extract_order_id(text: str) -> str:
    match = re.search(r"\bORD-\d+\b", text, re.IGNORECASE)
    return match.group(0).upper() if match else ""


def _extract_reason(lower: str) -> str | None:
    reason_patterns = [
        ("Damaged on arrival", ("damaged", "broken", "cracked", "scratched", "torn")),
        ("Defective / not working", ("defective", "not working", "stopped working", "faulty", "issue", "problem")),
        ("Wrong item received", ("wrong item", "wrong product", "different item", "wrong size", "doesn't fit", "does not fit")),
        ("Quality not as expected", ("quality", "bad quality", "not good", "poor")),
        ("No longer needed / ordered by mistake", ("changed mind", "no longer need", "by mistake", "wrongly ordered", "ordered wrong", "don't want")),
    ]
    for label, keywords in reason_patterns:
        if any(kw in lower for kw in keywords):
            return label
    return None


def _extract_refund_preference(lower: str) -> str | None:
    if any(w in lower for w in ("wallet", "store credit", "shopease wallet", "instant")):
        return "ShopEase Wallet (Instant Credit)"
    if any(w in lower for w in ("original", "upi", "bank", "card", "account", "source")):
        return "Original Payment Method (3-5 business days)"
    return None


def _resolve_order_from_item(text: str, tools_used: list[str]) -> tuple[str, list[dict[str, Any]]]:
    """Try matching an order via product/item words in user text."""
    cleaned = re.sub(
        r"\b(i|need|want|to|have|got|received|delivered|a|an|the|my|for|on|with|about|refund|return|cancel|track|order|item|product|please|it|was|is|damaged|broken|defective|not|working|wrong|mistake)\b",
        " ",
        text.lower(),
    )
    cleaned = " ".join(cleaned.split())
    synonyms = {
        "earphones": "airbuds",
        "earbuds": "airbuds",
        "headset": "headphones",
        "watch": "smartwatch",
        "shoes": "sneakers",
        "bag": "backpack",
        "flask": "bottle",
    }
    for src, dst in synonyms.items():
        if src in cleaned:
            cleaned = cleaned.replace(src, dst)

    if not cleaned:
        return "", []

    res = _execute_tool("find_orders_by_item", {"item_query": cleaned})
    if res.get("count", 0) > 0:
        tools_used.append(_format_tool_badge("find_orders_by_item", {"item_query": cleaned}))
        orders = res["orders"]
        if len(orders) == 1:
            return orders[0]["order_id"], orders
        return "", orders
    return "", []


def _handle_refund_flow(
    session_id: str,
    text: str,
    lower: str,
    order_id: str,
    tools_used: list[str],
) -> dict[str, Any]:
    state = _DEMO_STATE.get(session_id, {})
    if state.get("intent") != "refund":
        state = {"intent": "refund", "order_id": None, "reason": None, "preference": None}

    if order_id:
        state["order_id"] = order_id
    elif not state.get("order_id"):
        matched_id, multi = _resolve_order_from_item(text, tools_used)
        if matched_id:
            state["order_id"] = matched_id
        elif multi:
            _DEMO_STATE[session_id] = state
            options = "\n".join(
                f"- **{o['order_id']}**: {', '.join(o['items'])} ({o['status']})" for o in multi
            )
            return {
                "reply": f"I found multiple orders matching that item. Which Order ID is this refund for?\n{options}",
                "tools_used": tools_used,
                "mode": "demo",
                "model": "demo-fallback",
            }

    reason = _extract_reason(lower)
    if reason:
        state["reason"] = reason

    pref = _extract_refund_preference(lower)
    if pref:
        state["preference"] = pref

    # Step 1: No Order ID identified yet -> explain brief reassurance + ask logical questions
    if not state.get("order_id"):
        _DEMO_STATE[session_id] = state
        return {
            "reply": (
                "I'd be happy to help you with a refund! Under our policy, eligible items can be returned within **7 days of delivery** and refunds take **3–5 business days** (or instant **ShopEase Wallet** credit).\n\n"
                "To get started, could you tell me:\n"
                "- **Which item or Order ID** (e.g., `ORD-1001`) is this refund for?\n"
                "- **What went wrong** (e.g., damaged, defective, wrong item, or changed mind)?"
            ),
            "tools_used": tools_used,
            "mode": "demo",
            "model": "demo-fallback",
        }

    # Step 2: We have an Order ID -> verify eligibility
    oid = state["order_id"]
    elig = _execute_tool("check_return_eligibility", {"order_id": oid})
    tools_used.append(_format_tool_badge("check_return_eligibility", {"order_id": oid}))

    if not elig.get("found"):
        _DEMO_STATE.pop(session_id, None)
        return {
            "reply": f"{elig['message']} Please share a valid Order ID if you'd like me to check another order.",
            "tools_used": tools_used,
            "mode": "demo",
            "model": "demo-fallback",
        }

    if not elig.get("eligible"):
        _DEMO_STATE.pop(session_id, None)
        status = elig.get("status", "")
        extra = ""
        if status in {"Processing", "In Transit", "Delayed"}:
            extra = f"\n- Since **{oid}** hasn't been delivered yet, would you like me to **cancel the order** for a refund instead?"
            _DEMO_STATE[session_id] = {"intent": "cancel", "order_id": oid}
        elif status == "Delivered":
            extra = "\n- If the product has a hardware defect under brand warranty, share the issue and I can guide you on a warranty claim."
        return {
            "reply": f"I checked **{oid}**, and it is currently **not eligible** for a standard return/refund.\n- {elig.get('reason')}{extra}",
            "tools_used": tools_used,
            "mode": "demo",
            "model": "demo-fallback",
        }

    items_str = ", ".join(elig["items"])
    amount = elig["refund_amount"]

    # Step 3: Ask for reason if still missing
    if not state.get("reason"):
        _DEMO_STATE[session_id] = state
        return {
            "reply": (
                f"Good news — **{oid}** ({items_str}, **₹{amount:,}**) is **eligible for return & refund** ({elig['days_remaining']} day(s) left in your 7-day window).\n\n"
                "Before I submit the pickup, please let me know:\n"
                "- **What is the reason** for the refund (damaged, defective, wrong item, or changed mind)?\n"
                "- **Where would you like the refund** — original payment method (3–5 days) or instant **ShopEase Wallet**?"
            ),
            "tools_used": tools_used,
            "mode": "demo",
            "model": "demo-fallback",
        }

    # Step 4: Ask refund preference if missing (unless user already confirmed generically)
    if not state.get("preference") and not any(w in lower for w in ("yes", "confirm", "proceed", "submit", "ok", "go ahead")):
        _DEMO_STATE[session_id] = state
        return {
            "reply": (
                f"Got it — I've noted the reason for **{oid}** ({items_str}) as **{state['reason']}**.\n\n"
                f"How would you like to receive your **₹{amount:,}** refund?\n"
                "- **Original Payment Method** (3–5 business days)\n"
                "- **ShopEase Wallet** (Instant credit)"
            ),
            "tools_used": tools_used,
            "mode": "demo",
            "model": "demo-fallback",
        }

    # Step 5: Submit the return/refund request
    pref = state.get("preference") or "Original Payment Method (3-5 business days)"
    created = _execute_tool(
        "create_return_request",
        {"order_id": oid, "reason": state["reason"], "refund_preference": pref},
    )
    tools_used.append(_format_tool_badge("create_return_request", {"order_id": oid}))
    _DEMO_STATE.pop(session_id, None)

    if not created.get("created"):
        return {
            "reply": f"I couldn't submit the return for **{oid}**: {created.get('reason', 'Unknown error')}",
            "tools_used": tools_used,
            "mode": "demo",
            "model": "demo-fallback",
        }

    return {
        "reply": (
            f"Your return & refund request is confirmed! (**Ticket ID: {created['ticket_id']}**)\n"
            f"- **Order:** {oid} ({items_str})\n"
            f"- **Reason:** {created['reason']}\n"
            f"- **Pickup Window:** {created['pickup_window']}\n"
            f"- **Refund Amount:** ₹{created['refund_amount']:,} → **{created['refund_preference']}**"
        ),
        "tools_used": tools_used,
        "mode": "demo",
        "model": "demo-fallback",
    }


def _demo_fallback_chat(session_id: str, user_message: str) -> dict[str, Any]:
    """Conversational smart fallback when no GEMINI_API_KEY is configured."""
    text = user_message.strip()
    lower = text.lower()
    order_id = _extract_order_id(text)
    tools_used: list[str] = []
    pending = _DEMO_STATE.get(session_id, {})

    # Check if user explicitly asks for pure policy info (e.g., "what is your refund policy")
    is_policy_question = any(
        phrase in lower
        for phrase in ("policy", "how long", "how many days", "do you accept", "do you have", "promo", "coupon", "discount", "student")
    )

    # Detect explicit intents
    wants_cancel = any(w in lower for w in ("cancel", "cancellation")) and "policy" not in lower
    wants_refund_or_return = (
        any(w in lower for w in ("refund", "return", "replace", "exchange", "damaged", "broken", "defective", "wrong item"))
        and not is_policy_question
    )
    wants_track = bool(order_id) or any(
        phrase in lower for phrase in ("track", "order status", "where is my", "late", "delayed", "delivery status")
    )

    # Continue pending multi-turn flow unless user switches to a clear new request
    if pending.get("intent") == "refund" and not wants_cancel and not is_policy_question and not any(
        w in lower for w in ("show", "find", "buy", "recommend", "search")
    ):
        return _handle_refund_flow(session_id, text, lower, order_id, tools_used)

    if pending.get("intent") == "cancel" and not wants_refund_or_return and not is_policy_question:
        if any(w in lower for w in ("no", "nevermind", "leave it", "don't")):
            _DEMO_STATE.pop(session_id, None)
            return {
                "reply": "No problem! I've left the order unchanged. Let me know if you need help with anything else.",
                "tools_used": [],
                "mode": "demo",
                "model": "demo-fallback",
            }
        target_id = order_id or pending.get("order_id", "")
        if not target_id:
            target_id, _ = _resolve_order_from_item(text, tools_used)
        if target_id and (order_id or pending.get("order_id") or any(w in lower for w in ("yes", "confirm", "sure", "please", "cancel"))):
            reason = _extract_reason(lower) or text
            res = _execute_tool("cancel_order", {"order_id": target_id, "reason": reason})
            tools_used.append(_format_tool_badge("cancel_order", {"order_id": target_id}))
            _DEMO_STATE.pop(session_id, None)
            if res.get("cancelled"):
                refund_note = (
                    f"₹{res['refund_amount']:,} will be refunded to your {res['payment_method']} within 3–5 business days."
                    if res.get("refund_amount", 0) > 0
                    else "No refund needed since it was Cash on Delivery."
                )
                return {
                    "reply": f"Order **{target_id}** has been **cancelled**.\n- {refund_note}",
                    "tools_used": tools_used,
                    "mode": "demo",
                    "model": "demo-fallback",
                }
            return {
                "reply": f"Sorry, **{target_id}** could not be cancelled.\n- Reason: {res.get('reason') or res.get('message')}",
                "tools_used": tools_used,
                "mode": "demo",
                "model": "demo-fallback",
            }

    if pending.get("intent") == "track" and not wants_cancel and not wants_refund_or_return and not is_policy_question:
        if not order_id:
            matched_id, _ = _resolve_order_from_item(text, tools_used)
            order_id = matched_id

    # 1. Cancel order intent
    if wants_cancel:
        if not order_id:
            matched_id, _ = _resolve_order_from_item(text, tools_used)
            order_id = matched_id
        if not order_id:
            _DEMO_STATE[session_id] = {"intent": "cancel"}
            return {
                "reply": (
                    "I can help you cancel an order right away.\n"
                    "- Which **Order ID** (e.g., `ORD-1004`) or **item** would you like to cancel?\n"
                    "- What is the **reason** for cancellation?"
                ),
                "tools_used": tools_used,
                "mode": "demo",
                "model": "demo-fallback",
            }
        _DEMO_STATE.pop(session_id, None)
        res = _execute_tool("cancel_order", {"order_id": order_id, "reason": _extract_reason(lower) or "Customer requested cancellation"})
        tools_used.append(_format_tool_badge("cancel_order", {"order_id": order_id}))
        if not res.get("found"):
            reply = res["message"]
        elif res.get("cancelled"):
            refund_note = (
                f"Refund of ₹{res['refund_amount']:,} will be credited to your {res['payment_method']} account within 3-5 business days."
                if res.get("refund_amount", 0) > 0
                else "No refund needed since it was Cash on Delivery."
            )
            reply = f"Order **{order_id}** has been **cancelled**.\n- {refund_note}"
        else:
            reply = f"Sorry, **{order_id}** could not be cancelled.\n- Reason: {res.get('reason')}"
        return {"reply": reply, "tools_used": tools_used, "mode": "demo", "model": "demo-fallback"}

    # 2. Refund / return conversational flow
    if wants_refund_or_return:
        return _handle_refund_flow(session_id, text, lower, order_id, tools_used)

    # 3. Order tracking intent
    if wants_track:
        if not order_id:
            _DEMO_STATE[session_id] = {"intent": "track"}
            return {
                "reply": "I'd be glad to check on your delivery! Please share your **Order ID** (e.g., `ORD-1002` or `ORD-1007`) or the **item name** you ordered.",
                "tools_used": [],
                "mode": "demo",
                "model": "demo-fallback",
            }
        _DEMO_STATE.pop(session_id, None)
        res = _execute_tool("track_order", {"order_id": order_id})
        tools_used.append(_format_tool_badge("track_order", {"order_id": order_id}))
        if not res.get("found"):
            reply = res["message"]
        else:
            eta = res.get("estimated_delivery") or (
                f"Delivered on {res['delivered_date']}" if res.get("delivered_date") else "Not applicable"
            )
            reply = (
                f"**Order {res['order_id']}** ({res.get('customer_name', 'Customer')}) — **{res['status']}**\n"
                f"- Items: {', '.join(res['items'])}\n"
                f"- Total: ₹{res['total']:,} ({res['payment_method']})\n"
                f"- Delivery: {eta}\n"
                f"- Update: {res['tracking_note']}"
            )
            if res["status"] == "Delayed":
                reply += "\n\nWould you like me to keep monitoring this shipment, or would you prefer to cancel it for a full refund?"
                _DEMO_STATE[session_id] = {"intent": "cancel", "order_id": order_id}
        return {"reply": reply, "tools_used": tools_used, "mode": "demo", "model": "demo-fallback"}

    # 4. Store policies (word-boundary match avoids 'cod' matching 'codes')
    policy_map = {
        "offers": ("offer", "offers", "discount", "discounts", "coupon", "coupons", "promo", "promo code", "promo codes", "student discount"),
        "warranty": ("warranty", "guarantee"),
        "shipping": ("ship", "shipping", "delivery", "free delivery", "express"),
        "returns": ("return policy", "exchange", "replacement"),
        "refunds": ("refund", "refunds", "money back"),
        "cancellation": ("cancel policy", "cancellation policy"),
        "payments": ("payment", "payments", "cod", "cash on delivery", "upi", "pay"),
    }
    for topic, keywords in policy_map.items():
        if any(re.search(rf"\b{re.escape(kw)}\b", lower) for kw in keywords):
            _DEMO_STATE.pop(session_id, None)
            res = _execute_tool("get_store_policies", {"topic": topic})
            tools_used.append(_format_tool_badge("get_store_policies", {"topic": topic}))
            return {
                "reply": f"**ShopEase {topic.title()} Policy:**\n- {res['policy']}",
                "tools_used": tools_used,
                "mode": "demo",
                "model": "demo-fallback",
            }

    # 4b. Greeting / help (check before product search so "hi"/"hello" don't search the catalog)
    greeting_words = {"hi", "hii", "hello", "hey", "helo", "hola", "namaste", "help", "start"}
    stripped_alpha = re.sub(r"[^a-z\s]", "", lower).strip()
    if stripped_alpha in greeting_words or stripped_alpha in {"good morning", "good afternoon", "good evening"}:
        _DEMO_STATE.pop(session_id, None)
        return {
            "reply": (
                "Hi! I'm **ShopEase AI**, your online shopping & support assistant.\n\n"
                "You can ask me to:\n"
                "- **Find products** (e.g., *\"Wireless earbuds under ₹2,500\"*)\n"
                "- **Track an order** (e.g., *\"Track ORD-1002\"*)\n"
                "- **Request a return or refund** (e.g., *\"I need a refund\"*)\n"
                "- **Cancel an order** (e.g., *\"Cancel ORD-1004\"*)\n"
                "- **Ask store policies** (shipping, warranty, promo codes, payments)"
            ),
            "tools_used": [],
            "mode": "demo",
            "model": "demo-fallback",
        }

    # 5. Product search (with follow-up budget refinement)
    price_match = re.search(r"(?:under|below|less than|max|<=?)\s*(?:rs\.?|inr|₹)?\s*(\d[\d,]*)", lower)
    max_price = float(price_match.group(1).replace(",", "")) if price_match else None

    clean_query = re.sub(
        r"\b(show|find|search|recommend|suggest|buy|need|want|me|some|best|good|gift|cheap|cheaper|budget|under|below|less|than|for|with|in|products|items|inr|rs|₹|\d+)\b",
        " ",
        lower,
    )
    clean_query = " ".join(clean_query.split())
    synonyms = {
        "earphones": "earbuds",
        "headset": "headphones",
        "watch": "smartwatch",
        "shoes": "sneakers",
        "bag": "backpack",
        "flask": "bottle",
        "tshirt": "t-shirt",
        "tee": "t-shirt",
        "camera": "webcam",
    }
    for src, dst in synonyms.items():
        clean_query = clean_query.replace(src, dst)

    if not clean_query and max_price is not None and pending.get("intent") == "shop":
        clean_query = pending.get("last_query", "")

    if clean_query or max_price is not None or any(w in lower for w in ("product", "catalog", "buy", "recommend", "shop", "gift")):
        args = {"query": clean_query, "max_price": max_price, "in_stock_only": False}
        res = _execute_tool("search_products", args)
        tools_used.append(_format_tool_badge("search_products", {"query": clean_query or "all"}))
        _DEMO_STATE[session_id] = {"intent": "shop", "last_query": clean_query}

        if res["count"] == 0:
            reply = (
                "I couldn't find exact matches for that filter. Would you like to raise your budget slightly, "
                "or browse popular items like **earbuds**, **smartwatch**, **sneakers**, **backpack**, or **kettle**?"
            )
        else:
            lines = [f"Here are **{res['count']}** matching product(s) from ShopEase:"]
            for p in res["products"][:5]:
                stock = "In Stock" if p["in_stock"] else "Out of Stock"
                lines.append(
                    f"- **{p['name']}** — ₹{p['price']:,} ({p['rating']}★, {stock})\n  _{p['highlights']}_"
                )
            if max_price is None:
                lines.append("\nWant me to filter these by a **budget** (e.g., *\"under ₹1,500\"*) or check **student promo codes**?")
            reply = "\n".join(lines)
        return {"reply": reply, "tools_used": tools_used, "mode": "demo", "model": "demo-fallback"}

    # 6. Greeting / help
    _DEMO_STATE.pop(session_id, None)
    return {
        "reply": (
            "Hi! I'm **ShopEase AI**, your online shopping & support assistant.\n\n"
            "You can ask me to:\n"
            "- **Find products** (e.g., *\"Wireless earbuds under ₹2,500\"*)\n"
            "- **Track an order** (e.g., *\"Track ORD-1002\"*)\n"
            "- **Request a return or refund** (e.g., *\"I need a refund\"*)\n"
            "- **Cancel an order** (e.g., *\"Cancel ORD-1004\"*)\n"
            "- **Ask store policies** (shipping, warranty, promo codes, payments)"
        ),
        "tools_used": [],
        "mode": "demo",
        "model": "demo-fallback",
    }


def generate_chat_reply(
    session_id: str,
    user_message: str,
    api_key_override: str | None = None,
) -> dict[str, Any]:
    """Generate a reply using Gemini AI when configured, or conversational demo fallback."""
    api_key = get_configured_api_key(api_key_override)
    if not api_key:
        return _demo_fallback_chat(session_id=session_id, user_message=user_message)

    try:
        return _run_gemini_chat(session_id=session_id, user_message=user_message, api_key=api_key)
    except Exception as exc:
        return {
            "reply": (
                f"I couldn't reach the Gemini API (`{type(exc).__name__}`). "
                "Please verify your `GEMINI_API_KEY` in `.env`."
            ),
            "tools_used": [],
            "mode": "error",
            "model": MODEL_NAME,
            "error": str(exc),
        }
