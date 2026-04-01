"""Send push notifications via ntfy.sh — pure Python."""

import httpx


async def send_ntfy(
    topic: str,
    title: str,
    message: str,
    link: str,
    tags: str = "chart_with_upwards_trend",
) -> bool:
    """Send a push notification via ntfy.sh."""
    headers = {
        "Title": title,
        "Tags": tags,
        "Click": link,
    }
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"https://ntfy.sh/{topic}",
            content=message,
            headers=headers,
        )
        resp.raise_for_status()
    return True
