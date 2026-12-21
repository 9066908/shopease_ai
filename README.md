# ShopEase AI — Commercial Shopping & Support Chatbot

A college-ready AI chatbot built for **ShopEase**, an online retail marketplace. It combines **Google Gemini (`gemini-3.5-flash-lite`)** with **Function Calling (Tools)** so the AI can search a product catalog, track orders, check return eligibility, cancel orders, and answer store policies.

## Features
- **Live Gemini AI + Function Calling** (`google-genai` Interactions API)
- **Demo Fallback Mode**: Works even without an API key so you can test the UI and sample data immediately
- **5 Built-in Store Tools**:
  - `search_products`: Filter products by keyword, category, or max price in INR (`₹`)
  - `track_order`: Look up order status, items, payment method, and delivery ETA (`ORD-1001` to `ORD-1009`)
  - `check_return_eligibility`: Checks the 7-day return window automatically
  - `cancel_order`: Cancels `Processing` / `In Transit` orders and updates live state
  - `get_store_policies`: Answers shipping, returns, refunds, cancellation, payments, warranty, and promo offer queries
- **Modern Web UI**: Quick-try prompts, live sample order cards, and tool-call badges

## Teacher Demo Script (Quick Walkthrough)
1. **Product Search**: `"Show wireless earbuds or headphones under ₹2,500"` or `"Recommend student items under ₹1,000"`
2. **Live Tracking & Delays**: `"Track ORD-1002"` (Out for Delivery) and `"Why is ORD-1007 delayed?"`
3. **Return Policy Logic**: `"Can I return ORD-1001?"` (Eligible — 4 days old) vs `"Can I return ORD-1003?"` (Expired — 17 days old)
4. **Live Order Cancellation**: `"Cancel ORD-1004"` (succeeds & updates sidebar live) vs `"Cancel ORD-1002"` (blocked because Out for Delivery)
5. **Offers & Policies**: `"Do you have any student discounts or promo codes?"`

## Quick Setup

1. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
2. *(Recommended for full AI mode)* Copy `.env.example` to `.env` and add your free Gemini API key from Google AI Studio:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
3. Start the server:
   ```powershell
   python app.py
   ```
4. Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

## Project Structure
- `app.py` — Starlette + Uvicorn web server & API endpoints
- `ai_engine.py` — Gemini Interactions API multi-turn chat + tool-execution loop + demo fallback
- `store_tools.py` — Product search, order tracking, return check, cancellation, and policy tools
- `data/store_data.json` — Sample catalog (22 products), 9 mock orders, and store policies
- `static/` — Web chat UI (`index.html`, `styles.css`, `app.js`)
