# Quartz API

The status endpoint returns the current state.

## Status endpoint

Call `GET /status` for a JSON response.

```python
def status():
    return {"state": "ready"}
```

## Quotas

| Tier | Requests |
| ---- | -------- |
| Test | 20       |

The refill formula is $r(t)=t/3$.
