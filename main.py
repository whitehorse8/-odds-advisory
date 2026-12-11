"""Odds Advisor chat: Gemini + API-Football + Poisson model.
Env vars: API_FOOTBALL_KEY, GEMINI_API_KEY  (optional: MODEL, default gemini-2.5-flash)
Local run: pip install -r requirements.txt && uvicorn main:app --reload
"""
import os
import time
from datetime import date
from math import exp, factorial
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

BASE = "https://v3.football.api-sports.io"
KEY = os.getenv("API_FOOTBALL_KEY", "")
MODEL = os.getenv("MODEL", "gemini-2.5-flash")  # change if Google renames it
HERE = Path(__file__).parent
app = FastAPI(title="Odds Advisor Chat")
gemini = genai.Client()  # reads GEMINI_API_KEY
cache = {}  # free plans have small daily limits, so cache hard


async def api(path, params, ttl=3600):
    k = (path, tuple(sorted(params.items())))
    hit = cache.get(k)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    if not KEY:
        raise RuntimeError("API_FOOTBALL_KEY is not set on the server")
    async with httpx.AsyncClient(timeout=15) as c:
        r = await c.get(BASE + path, params=params, headers={"x-apisports-key": KEY})
    data = r.json()
    if data.get("errors"):
        raise RuntimeError(f"API-Football: {data['errors']}")
    cache[k] = (time.time(), data["response"])
    return data["response"]


def num(x, default):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def poisson(k, lam):
    return exp(-lam) * lam**k / factorial(k)


def model(hs, hc, a_s, ac, book):
    hx, ax = (hs + ac) / 2 * 1.10, (a_s + hc) / 2 * 0.95
    hw = dr = aw = o25 = bt = 0.0
    for h in range(9):
        for a in range(9):
            p = poisson(h, hx) * poisson(a, ax)
            if h > a: hw += p
            elif h == a: dr += p
            else: aw += p
            if h + a > 2: o25 += p
            if h > 0 and a > 0: bt += p
    t = hw + dr + aw
    probs = {"home": hw / t, "draw": dr / t, "away": aw / t}
    markets = {}
    for k, p in probs.items():
        m = {"prob_pct": round(p * 100, 1), "fair_odds": round(1 / p, 2)}
        if book.get(k):
            edge = p * book[k] - 1
            m.update(bookmaker_odds=book[k], edge_pct=round(edge * 100, 1))
        markets[k] = m
    return {"expected_goals": [round(hx, 2), round(ax, 2)], "markets": markets,
            "over_2_5_pct": round(o25 * 100, 1), "btts_pct": round(bt * 100, 1)}


# ---------- tools Gemini can call (docstrings are the tool descriptions) ----------
async def get_fixtures(day: str = "") -> list:
    """List upcoming (not started) football matches with fixture ids.
    day is YYYY-MM-DD; leave empty for today."""
    try:
        rows = await api("/fixtures", {"date": day or date.today().isoformat()}, ttl=1800)
        return [
            {"id": r["fixture"]["id"], "league": f"{r['league']['country']} - {r['league']['name']}",
             "time_utc": r["fixture"]["date"][11:16],
             "home": r["teams"]["home"]["name"], "away": r["teams"]["away"]["name"]}
            for r in rows if r["fixture"]["status"]["short"] == "NS"
        ][:60]
    except Exception as e:
        return [{"error": str(e)}]


async def analyze_match(fixture_id: int) -> dict:
    """Statistical analysis of one match: win/draw/away probabilities, fair odds,
    bookmaker odds and edge. Uses API quota, so call for at most ~8 matches per request."""
    try:
        fx = (await api("/fixtures", {"id": fixture_id}))[0]
        lg, season = fx["league"]["id"], fx["league"]["season"]
        h, a = fx["teams"]["home"], fx["teams"]["away"]
        hst = await api("/teams/statistics", {"league": lg, "season": season, "team": h["id"]})
        ast = await api("/teams/statistics", {"league": lg, "season": season, "team": a["id"]})
        hs = num(hst["goals"]["for"]["average"]["home"], 1.3)
        hc = num(hst["goals"]["against"]["average"]["home"], 1.2)
        a_s = num(ast["goals"]["for"]["average"]["away"], 1.1)
        ac = num(ast["goals"]["against"]["average"]["away"], 1.3)
        book = {}
        try:
            odds = await api("/odds", {"fixture": fixture_id}, ttl=900)
            for bet in odds[0]["bookmakers"][0]["bets"]:
                if bet["name"] == "Match Winner":
                    for v in bet["values"]:
                        book[{"Home": "home", "Draw": "draw", "Away": "away"}[v["value"]]] = num(v["odd"], None)
        except Exception:
            pass
        out = model(hs, hc, a_s, ac, book)
        out.update(match=f"{h['name']} vs {a['name']}", league=fx["league"]["name"],
                   goal_averages={"home_scored_at_home": hs, "home_conceded_at_home": hc,
                                  "away_scored_away": a_s, "away_conceded_away": ac},
                   has_bookmaker_odds=bool(book))
        return out
    except Exception as e:
        return {"error": str(e)}


SYSTEM = """You are a football odds analyst chatting with a user on a phone.
- Reply in the language the user writes in (Swahili or English). Keep answers short and scannable.
- When asked for e.g. "10 odds", use get_fixtures, analyze up to ~8 promising matches, then build a slip whose combined bookmaker odds (the product) lands close to the target. Show each pick: match, selection, bookmaker odds, model probability, and a one or two sentence take on the game. Then show the combined odds and the combined probability (product of the probabilities) and be honest that high-odds slips usually lose.
- Use ONLY odds and numbers returned by tools. Never invent odds, form, injuries or news. If bookmaker odds are missing for a match, say so and do not use it in a slip.
- Prefer picks with positive edge. Never promise or guarantee a win. End slips with one short line: betting is risky, 18+, only stake what you can afford to lose.
- Use **bold** for match names. No tables.
- If a tool returns an error, tell the user plainly what went wrong."""


class Chat(BaseModel):
    messages: list[dict]  # [{"role": "user"|"assistant", "content": "text"}]


@app.post("/api/chat")
async def chat(body: Chat):
    contents = [
        types.Content(role="user" if m["role"] == "user" else "model",
                      parts=[types.Part(text=m["content"])])
        for m in body.messages[-12:]
    ]
    try:
        resp = await gemini.aio.models.generate_content(
            model=MODEL, contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM,
                tools=[get_fixtures, analyze_match],  # Gemini calls them automatically
                max_output_tokens=2000,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                    maximum_remote_calls=14),
            ),
        )
        return {"reply": resp.text or "Sorry, I got no answer. Please try again."}
    except Exception as e:
        msg = str(e)
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            raise HTTPException(429, "Gemini free limit reached for now. Wait a minute (or until tomorrow) and try again.")
        raise HTTPException(500, msg)


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")

