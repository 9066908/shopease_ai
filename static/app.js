const chatMessages = document.getElementById("chatMessages");
const chatForm = document.getElementById("chatForm");
const chatInput = document.getElementById("chatInput");
const sendBtn = document.getElementById("sendBtn");
const newChatBtn = document.getElementById("newChatBtn");
const resetOrdersBtn = document.getElementById("resetOrdersBtn");
const ordersList = document.getElementById("ordersList");
const toggleDemoBtn = document.getElementById("toggleDemoBtn");
const demoDrawerBody = document.getElementById("demoDrawerBody");

let sessionId = crypto.randomUUID ? crypto.randomUUID() : `sess-${Date.now()}`;

function escapeHtml(str) {
  return str
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function formatMessageHtml(raw) {
  const escaped = escapeHtml(raw);
  const lines = escaped.split("\n");
  let html = "";
  let inList = false;

  for (const line of lines) {
    const trimmed = line.trim();
    if (trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
      if (!inList) {
        html += "<ul>";
        inList = true;
      }
      html += `<li>${inlineFormat(trimmed.slice(2))}</li>`;
    } else {
      if (inList) {
        html += "</ul>";
        inList = false;
      }
      if (trimmed) {
        html += `<p style="margin: 0 0 6px;">${inlineFormat(trimmed)}</p>`;
      }
    }
  }
  if (inList) html += "</ul>";
  return html || inlineFormat(escaped);
}

function inlineFormat(text) {
  return text
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/_(.+?)_/g, "<em>$1</em>")
    .replace(/`([^`]+)`/g, "<code>$1</code>");
}

function appendMessage(role, text, toolsUsed = []) {
  const wrapper = document.createElement("div");
  wrapper.className = `msg ${role}`;

  if (role === "bot" && toolsUsed.length > 0) {
    const pills = document.createElement("div");
    pills.className = "tool-pills";
    for (const tool of toolsUsed) {
      const pill = document.createElement("span");
      pill.className = "tool-pill";
      pill.textContent = tool;
      pills.appendChild(pill);
    }
    wrapper.appendChild(pills);
  }

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  if (role === "user") {
    bubble.textContent = text;
  } else {
    bubble.innerHTML = formatMessageHtml(text);
  }

  wrapper.appendChild(bubble);
  chatMessages.appendChild(wrapper);
  chatMessages.scrollTop = chatMessages.scrollHeight;
  return wrapper;
}

function renderOrders(orders) {
  if (!orders || orders.length === 0) {
    ordersList.innerHTML = '<p class="muted">No sample orders found.</p>';
    return;
  }
  ordersList.innerHTML = "";
  for (const order of orders) {
    const card = document.createElement("div");
    card.className = "order-card";
    const badgeClass = order.status.toLowerCase().replaceAll(" ", "-");
    card.innerHTML = `
      <div class="order-top">
        <span>${escapeHtml(order.order_id)}</span>
        <span class="order-badge ${escapeHtml(badgeClass)}">${escapeHtml(order.status)}</span>
      </div>
      <div class="order-items">${escapeHtml(order.items.join(", "))} — ₹${Number(order.total).toLocaleString("en-IN")}</div>
    `;
    card.addEventListener("click", () => {
      sendMessage(`Track order ${order.order_id}`);
    });
    ordersList.appendChild(card);
  }
}

async function refreshCatalog() {
  try {
    const res = await fetch("/api/catalog");
    const data = await res.json();
    renderOrders(data.orders || []);
  } catch {
    ordersList.innerHTML = '<p class="muted">Could not load sample orders.</p>';
  }
}

function showWelcome() {
  chatMessages.innerHTML = "";
  appendMessage(
    "bot",
    "Welcome to **ShopEase AI**! How can I help you today?\n\nYou can ask me to search products, track an order, check return eligibility, cancel an order, or explain our store policies."
  );
}

async function sendMessage(text) {
  const message = text.trim();
  if (!message) return;

  appendMessage("user", message);
  chatInput.value = "";
  sendBtn.disabled = true;

  const typingNode = appendMessage("bot", "Thinking...");
  typingNode.querySelector(".bubble").classList.add("typing");

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        session_id: sessionId,
      }),
    });
    const data = await res.json();
    typingNode.remove();

    if (!res.ok) {
      appendMessage("bot", data.error || "Something went wrong.");
    } else {
      appendMessage("bot", data.reply, data.tools_used || []);
      refreshCatalog();
    }
  } catch {
    typingNode.remove();
    appendMessage("bot", "Network error: Could not reach the ShopEase backend server.");
  } finally {
    sendBtn.disabled = false;
    chatInput.focus();
  }
}

toggleDemoBtn.addEventListener("click", () => {
  const isHidden = demoDrawerBody.classList.toggle("hidden");
  toggleDemoBtn.setAttribute("aria-expanded", String(!isHidden));
});

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendMessage(chatInput.value);
});

document.getElementById("quickPrompts").addEventListener("click", (e) => {
  const btn = e.target.closest(".prompt-chip");
  if (btn) {
    sendMessage(btn.dataset.prompt);
  }
});

newChatBtn.addEventListener("click", async () => {
  await fetch("/api/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, reset_orders: false }),
  });
  sessionId = crypto.randomUUID ? crypto.randomUUID() : `sess-${Date.now()}`;
  showWelcome();
});

resetOrdersBtn.addEventListener("click", async () => {
  const res = await fetch("/api/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, reset_orders: true }),
  });
  const data = await res.json();
  if (data.catalog?.orders) {
    renderOrders(data.catalog.orders);
  }
  appendMessage("bot", "Sample order statuses have been reset to their original demo values.");
});

showWelcome();
refreshCatalog();
