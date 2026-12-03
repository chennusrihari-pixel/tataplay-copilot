"""Part D task 1 demonstrations (a)-(d)."""
import mock_llm
from llm_client import call_llm, STATS, reset_stats

msg = [{"role": "user", "content": "hello"}]
ok_headers = {"Authorization": "Bearer x", "Content-Type": "application/json"}
payload = {"model": "openai/gpt-4o-mini", "messages": msg}

# (a) 401 and 404
mock_llm.reset()
print("(a) no Authorization header ->", mock_llm.post(mock_llm.URL, headers={}, json=payload).status_code)
mock_llm.reset()
print("(a) wrong URL ->", mock_llm.post("https://wrong.example/api", headers=ok_headers, json=payload).status_code)

# (b) finish_reason = length
mock_llm.reset()
r = mock_llm.post(mock_llm.URL, headers=ok_headers, json={**payload, "max_tokens": 3})
print("(b) finish_reason with max_tokens=3 ->", r.json()["choices"][0]["finish_reason"])

# (c) no memory
mock_llm.reset()
print("(c) alone ->", call_llm([{"role": "user", "content": "What is my name?"}]))
mock_llm.reset()
print("(c) with history ->", call_llm([
    {"role": "user", "content": "My name is Asha."},
    {"role": "assistant", "content": "Nice to meet you, Asha."},
    {"role": "user", "content": "What is my name?"}]))

# (d) 30 calls, 3 rate limits recovered, 33 calls to post
mock_llm.reset(); reset_stats()
for _ in range(30):
    call_llm(msg)
print("(d) rate-limited responses recovered:", STATS["rate_limited"],
      "| total calls to post:", mock_llm._state["calls"])