# Remote Access Guide — Calling the Query Preprocessing API from Another Computer

This guide explains how another computer can call the Query Preprocessing REST API over either **the public internet** or **the same local Wi-Fi / LAN**.

---

## 1. Choose Your Base URL

| Access Method | When to Use | Base URL |
| :--- | :--- | :--- |
| **Public Internet (Cloudflare Tunnel)** | Caller is on any network / outside your Wi-Fi | `https://championships-compile-vic-riverside.trycloudflare.com` *(active while `cloudflared` is running; changes on restart)* |
| **Same Wi-Fi / LAN** | Caller is on the same Wi-Fi/router | `http://192.168.0.147:8000` *(your host PC's Wi-Fi IPv4)* |

> [!NOTE]
> - On the **host PC** (this machine), keep the server and tunnel running using `.\scripts\expose.ps1`. Whenever you restart `expose.ps1`, copy the new `https://*.trycloudflare.com` URL printed in the terminal.
> - If another PC on the **same Wi-Fi** cannot reach `http://192.168.0.147:8000`, allow port `8000` in Windows Defender Firewall on the host PC (run PowerShell as Administrator):
>   ```powershell
>   New-NetFirewallRule -DisplayName "Query Preprocessing API 8000" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow
>   ```

---

## 2. Quick Check in Any Browser

From the other computer, open:

- **Health Check**: `<BASE_URL>/health`  
  Expected response:
  ```json
  {
    "status": "ok",
    "model": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "nim_api_key_configured": true,
    "endpoint_api_key_required": false
  }
  ```
- **Interactive Swagger UI (test in browser)**: `<BASE_URL>/docs`  
  Click **`POST /preprocess`** → **`Try it out`** → enter your JSON → **`Execute`**.

---

## 3. API Reference

### `POST /preprocess`
- **Headers**: `Content-Type: application/json` *(add `X-API-Key: <key>` only if `ENDPOINT_API_KEY` is set in `.env`)*
- **Request Body**:
  ```json
  {
    "query": "Hey, how paged atention maneg kv cach in vllm?",
    "session_id": "remote-user-1"
  }
  ```
- **Response (`200 OK`)**:
  ```json
  {
    "original_query": "Hey, how paged atention maneg kv cach in vllm?",
    "structured_query": "How does PagedAttention manage the KV cache in vLLM?",
    "decomposed_queries": [
      {
        "id": "q1",
        "query": "How does PagedAttention work in vLLM?"
      },
      {
        "id": "q2",
        "query": "How does vLLM manage the KV cache using PagedAttention?"
      }
    ]
  }
  ```

### `POST /session/reset`
Clears stored conversation context for a `session_id`:
```json
{
  "session_id": "remote-user-1"
}
```

---

## 4. Copy-Paste Examples (Run on the Other Computer)

Replace `BASE_URL` below with your active `https://*.trycloudflare.com` URL (or `http://192.168.0.147:8000` on the same Wi-Fi).

### Linux / macOS / Git Bash (`curl`)

```bash
BASE_URL="https://championships-compile-vic-riverside.trycloudflare.com"

curl -X POST "$BASE_URL/preprocess" \
  -H "Content-Type: application/json" \
  -d '{"query": "Explain how vLLM manages KV cache, how paged atention works, and how continuous batching improves throuput.", "session_id": "pc2"}'
```

### Windows PowerShell (`Invoke-RestMethod`)

```powershell
$BaseUrl = "https://championships-compile-vic-riverside.trycloudflare.com"
$Body = @{
    query      = "Hey, how paged atention maneg kv cach in vllm?"
    session_id = "pc2"
} | ConvertTo-Json

Invoke-RestMethod -Uri "$BaseUrl/preprocess" -Method Post -ContentType "application/json" -Body $Body | ConvertTo-Json -Depth 5
```

### Python (`requests`)

```python
import requests

BASE_URL = "https://championships-compile-vic-riverside.trycloudflare.com"

# Turn 1
r1 = requests.post(
    f"{BASE_URL}/preprocess",
    json={"query": "Explain vLLM PagedAttention.", "session_id": "pc2"},
    timeout=30,
)
print("Turn 1:", r1.json())

# Turn 2 (resolves "it" using Turn 1's conversation state for session_id="pc2")
r2 = requests.post(
    f"{BASE_URL}/preprocess",
    json={"query": "How does it handle memory fragmentation?", "session_id": "pc2"},
    timeout=30,
)
print("Turn 2:", r2.json())
```

### JavaScript / Node.js (`fetch`)

```javascript
const BASE_URL = "https://championships-compile-vic-riverside.trycloudflare.com";

const res = await fetch(`${BASE_URL}/preprocess`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    query: "Hey, how paged atention maneg kv cach in vllm?",
    session_id: "pc2",
  }),
});
const data = await res.json();
console.log(data);
```

---

## 5. Multi-User Tip & Optional Security

- **Separate Users via `session_id`**: Always give each user/computer its own `session_id` (e.g., `"alice"`, `"bob"`, or a UUID) so conversation history from one person does not mix with another's follow-up questions.
- **Require an API Key (Optional)**: To restrict access, set `ENDPOINT_API_KEY=your-secret-token` in `endpoint_expose/.env` and restart the server. Remote callers must then include the header `X-API-Key: your-secret-token`.
