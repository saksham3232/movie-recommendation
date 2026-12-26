import os
import pickle
import asyncio
from contextlib import asynccontextmanager
from typing import Optional, List, Dict, Any, Tuple

import numpy as np
import pandas as pd
import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv


# =========================
# ENV
# =========================
load_dotenv()
TMDB_API_KEY = os.getenv("TMDB_API_KEY")

TMDB_HOST = "api.themoviedb.org"
TMDB_BASE = f"https://{TMDB_HOST}/3"
TMDB_IMG_500 = "https://image.tmdb.org/t/p/w500"

# Some networks return a blocked/wrong IP for api.themoviedb.org from local DNS.
# If the normal hostname fails, we resolve the real IPs over DNS-over-HTTPS and
# connect to them directly (with the correct SNI/Host).
TMDB_DOH_IPS: List[str] = []
TMDB_PINNED_IP: Optional[str] = None

# On Render: add TMDB_API_KEY under Environment (the .env file is not deployed)
if not TMDB_API_KEY:
    raise RuntimeError(
        "TMDB_API_KEY missing. Locally put it in .env as TMDB_API_KEY=xxxx, "
        "on Render add it in the Environment tab."
    )


# =========================
# PICKLE GLOBALS
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DF_PATH = os.path.join(BASE_DIR, "df.pkl")
INDICES_PATH = os.path.join(BASE_DIR, "indices.pkl")
TFIDF_MATRIX_PATH = os.path.join(BASE_DIR, "tfidf_matrix.pkl")
# tfidf.pkl (the vectorizer) is NOT needed for recommendations, so it is not
# loaded. This saves RAM, which matters on Render's 512 MB free tier.

df: Optional[pd.DataFrame] = None
indices_obj: Any = None
tfidf_matrix: Any = None
TITLE_TO_IDX: Optional[Dict[str, int]] = None

# Shared HTTP client (reused connections = faster TMDB calls)
http_client: Optional[httpx.AsyncClient] = None

# Limit concurrent TMDB calls so we don't hammer the API
TMDB_SEMAPHORE = asyncio.Semaphore(6)


# =========================
# UTILS (needed by startup)
# =========================
def _norm_title(t: str) -> str:
    return str(t).strip().lower()


def build_title_to_idx_map(indices: Any) -> Dict[str, int]:
    """
    indices.pkl can be:
    - dict(title -> index)
    - pandas Series (index=title, value=index)
    We normalize into TITLE_TO_IDX.
    """
    title_to_idx: Dict[str, int] = {}
    try:
        for k, v in indices.items():
            title_to_idx[_norm_title(k)] = int(v)
        return title_to_idx
    except Exception:
        raise RuntimeError(
            "indices.pkl must be dict or pandas Series-like (with .items())"
        )


# =========================
# LIFESPAN: LOAD PICKLES + HTTP CLIENT
# =========================
@asynccontextmanager
async def lifespan(app: FastAPI):
    global df, indices_obj, tfidf_matrix, TITLE_TO_IDX, http_client

    # Load pickles (fail with a clear message in Render logs)
    for p in (DF_PATH, INDICES_PATH, TFIDF_MATRIX_PATH):
        if not os.path.exists(p):
            raise RuntimeError(f"Missing required file: {p}. Commit it to your repo.")

    with open(DF_PATH, "rb") as f:
        df = pickle.load(f)

    with open(INDICES_PATH, "rb") as f:
        indices_obj = pickle.load(f)

    with open(TFIDF_MATRIX_PATH, "rb") as f:
        tfidf_matrix = pickle.load(f)

    TITLE_TO_IDX = build_title_to_idx_map(indices_obj)

    if df is None or "title" not in df.columns:
        raise RuntimeError("df.pkl must contain a DataFrame with a 'title' column")

    http_client = httpx.AsyncClient(timeout=httpx.Timeout(20, connect=5))
    print("Startup OK: pickles loaded, HTTP client ready")

    yield

    await http_client.aclose()


# =========================
# FASTAPI APP
# =========================
app = FastAPI(title="Movie Recommender API", version="3.1", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,  # must be False when allow_origins is "*"
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================
# MODELS
# =========================
class TMDBMovieCard(BaseModel):
    tmdb_id: int
    title: str
    poster_url: Optional[str] = None
    release_date: Optional[str] = None
    vote_average: Optional[float] = None


class TMDBMovieDetails(BaseModel):
    tmdb_id: int
    title: str
    overview: Optional[str] = None
    release_date: Optional[str] = None
    poster_url: Optional[str] = None
    backdrop_url: Optional[str] = None
    genres: List[dict] = []


class TFIDFRecItem(BaseModel):
    title: str
    score: float
    tmdb: Optional[TMDBMovieCard] = None


class SearchBundleResponse(BaseModel):
    query: str
    movie_details: TMDBMovieDetails
    tfidf_recommendations: List[TFIDFRecItem]
    genre_recommendations: List[TMDBMovieCard]


# =========================
# UTILS
# =========================
def make_img_url(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    return f"{TMDB_IMG_500}{path}"


async def _doh_lookup(host: str) -> List[str]:
    """Resolve A records for host using public DNS-over-HTTPS services."""
    ips: List[str] = []
    queries = (
        (f"https://dns.google/resolve?name={host}&type=A", {}),
        (
            f"https://cloudflare-dns.com/dns-query?name={host}&type=A",
            {"accept": "application/dns-json"},
        ),
    )
    async with httpx.AsyncClient(timeout=8) as client:
        for url, headers in queries:
            try:
                r = await client.get(url, headers=headers)
                for ans in r.json().get("Answer", []):
                    ip = ans.get("data")
                    if ans.get("type") == 1 and ip and ip not in ips:
                        ips.append(ip)
                if ips:
                    return ips
            except Exception:
                continue
    return ips


async def _tmdb_request(
    client: httpx.AsyncClient, path: str, params: Dict[str, Any], ip: Optional[str]
) -> httpx.Response:
    if ip:
        # Connect to the resolved IP but keep TLS SNI and Host as the real name
        return await client.get(
            f"https://{ip}/3{path}",
            params=params,
            headers={"Host": TMDB_HOST},
            extensions={"sni_hostname": TMDB_HOST},
        )
    return await client.get(f"{TMDB_BASE}{path}", params=params)


async def tmdb_get(path: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Safe TMDB GET:
    - Tries normal DNS first, then DNS-over-HTTPS resolved IPs
    - Network errors -> 502
    - TMDB API errors -> 502 with detail
    """
    global TMDB_DOH_IPS, TMDB_PINNED_IP

    q = dict(params)
    q["api_key"] = TMDB_API_KEY

    client = http_client
    own_client = None
    if client is None:
        own_client = httpx.AsyncClient(timeout=httpx.Timeout(20, connect=5))
        client = own_client

    last_err: Optional[Exception] = None
    last_note = "unresolved"
    try:
        for round_no in range(3):
            if round_no == 0:
                targets: List[Optional[str]] = [TMDB_PINNED_IP]  # None = normal DNS
            else:
                if not TMDB_DOH_IPS:
                    TMDB_DOH_IPS = await _doh_lookup(TMDB_HOST)
                targets = [ip for ip in TMDB_DOH_IPS if ip != TMDB_PINNED_IP]
                if not targets:
                    break

            for ip in targets:
                try:
                    r = await _tmdb_request(client, path, q, ip)
                except httpx.RequestError as e:
                    last_err = e
                    last_note = f"{type(e).__name__} | {repr(e)}"
                    if ip == TMDB_PINNED_IP:
                        TMDB_PINNED_IP = None
                    continue

                content_type = r.headers.get("content-type", "")
                is_json = "json" in content_type.lower()

                if r.status_code == 200 and is_json:
                    if ip:
                        TMDB_PINNED_IP = ip
                    return r.json()

                if is_json:
                    # Real TMDB answer (bad key, not found, etc.) -> do not retry
                    raise HTTPException(
                        status_code=502, detail=f"TMDB error {r.status_code}: {r.text[:400]}"
                    )

                # HTML / non-JSON reply (blocked page, proxy error) -> try next target
                last_note = f"HTTP {r.status_code} non-JSON reply"
                if ip:
                    TMDB_PINNED_IP = None
                continue

        raise HTTPException(status_code=502, detail=f"TMDB request error: {last_note}")
    finally:
        if own_client is not None:
            await own_client.aclose()


async def tmdb_cards_from_results(
    results: List[dict], limit: int = 20
) -> List[TMDBMovieCard]:
    out: List[TMDBMovieCard] = []
    for m in (results or [])[:limit]:
        out.append(
            TMDBMovieCard(
                tmdb_id=int(m["id"]),
                title=m.get("title") or m.get("name") or "",
                poster_url=make_img_url(m.get("poster_path")),
                release_date=m.get("release_date"),
                vote_average=m.get("vote_average"),
            )
        )
    return out


async def tmdb_movie_details(movie_id: int) -> TMDBMovieDetails:
    data = await tmdb_get(f"/movie/{movie_id}", {"language": "en-US"})
    return TMDBMovieDetails(
        tmdb_id=int(data["id"]),
        title=data.get("title") or "",
        overview=data.get("overview"),
        release_date=data.get("release_date"),
        poster_url=make_img_url(data.get("poster_path")),
        backdrop_url=make_img_url(data.get("backdrop_path")),
        genres=data.get("genres", []) or [],
    )


async def tmdb_search_movies(query: str, page: int = 1) -> Dict[str, Any]:
    """Raw TMDB response for keyword search (MULTIPLE results)."""
    return await tmdb_get(
        "/search/movie",
        {
            "query": query,
            "include_adult": "false",
            "language": "en-US",
            "page": page,
        },
    )


async def tmdb_search_first(query: str) -> Optional[dict]:
    data = await tmdb_search_movies(query=query, page=1)
    results = data.get("results", [])
    return results[0] if results else None


# =========================
# TF-IDF Helpers
# =========================
def get_local_idx_by_title(title: str) -> int:
    if TITLE_TO_IDX is None:
        raise HTTPException(status_code=500, detail="TF-IDF index map not initialized")
    key = _norm_title(title)
    if key in TITLE_TO_IDX:
        return int(TITLE_TO_IDX[key])
    raise HTTPException(
        status_code=404, detail=f"Title not found in local dataset: '{title}'"
    )


def tfidf_recommend_titles(
    query_title: str, top_n: int = 10
) -> List[Tuple[str, float]]:
    """
    Returns list of (title, score) from local df using cosine similarity
    on the TF-IDF matrix.
    """
    if df is None or tfidf_matrix is None:
        raise HTTPException(status_code=500, detail="TF-IDF resources not loaded")

    idx = get_local_idx_by_title(query_title)

    qv = tfidf_matrix[idx]
    scores = (tfidf_matrix @ qv.T).toarray().ravel()

    order = np.argsort(-scores)

    out: List[Tuple[str, float]] = []
    for i in order:
        if int(i) == int(idx):
            continue
        try:
            title_i = str(df.iloc[int(i)]["title"])
        except Exception:
            continue
        out.append((title_i, float(scores[int(i)])))
        if len(out) >= top_n:
            break
    return out


async def attach_tmdb_card_by_title(title: str) -> Optional[TMDBMovieCard]:
    """
    Uses TMDB search by title to fetch poster for a local title.
    If not found, returns None (never crashes the endpoint).
    """
    try:
        async with TMDB_SEMAPHORE:
            m = await tmdb_search_first(title)
        if not m:
            return None
        return TMDBMovieCard(
            tmdb_id=int(m["id"]),
            title=m.get("title") or title,
            poster_url=make_img_url(m.get("poster_path")),
            release_date=m.get("release_date"),
            vote_average=m.get("vote_average"),
        )
    except Exception:
        return None


# =========================
# ROUTES
# =========================
@app.get("/")
def root():
    return {"status": "ok", "service": "Movie Recommender API"}


@app.get("/health")
def health():
    return {"status": "ok"}


# ---------- HOME FEED (TMDB) ----------
@app.get("/home", response_model=List[TMDBMovieCard])
async def home(
    category: str = Query("popular"),
    limit: int = Query(24, ge=1, le=50),
):
    """
    category:
      - trending (trending/movie/day)
      - popular, top_rated, upcoming, now_playing  (movie/{category})
    """
    try:
        if category == "trending":
            data = await tmdb_get("/trending/movie/day", {"language": "en-US"})
            return await tmdb_cards_from_results(data.get("results", []), limit=limit)

        if category not in {"popular", "top_rated", "upcoming", "now_playing"}:
            raise HTTPException(status_code=400, detail="Invalid category")

        data = await tmdb_get(f"/movie/{category}", {"language": "en-US", "page": 1})
        return await tmdb_cards_from_results(data.get("results", []), limit=limit)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Home route failed: {e}")


# ---------- TMDB KEYWORD SEARCH (MULTIPLE RESULTS) ----------
@app.get("/tmdb/search")
async def tmdb_search(
    query: str = Query(..., min_length=1),
    page: int = Query(1, ge=1, le=10),
):
    """Returns RAW TMDB shape with 'results' list."""
    return await tmdb_search_movies(query=query, page=page)


# ---------- MOVIE DETAILS (SAFE ROUTE) ----------
@app.get("/movie/id/{tmdb_id}", response_model=TMDBMovieDetails)
async def movie_details_route(tmdb_id: int):
    return await tmdb_movie_details(tmdb_id)


# ---------- GENRE RECOMMENDATIONS ----------
@app.get("/recommend/genre", response_model=List[TMDBMovieCard])
async def recommend_genre(
    tmdb_id: int = Query(...),
    limit: int = Query(18, ge=1, le=50),
):
    details = await tmdb_movie_details(tmdb_id)
    if not details.genres:
        return []

    genre_id = details.genres[0]["id"]
    discover = await tmdb_get(
        "/discover/movie",
        {
            "with_genres": genre_id,
            "language": "en-US",
            "sort_by": "popularity.desc",
            "page": 1,
        },
    )
    cards = await tmdb_cards_from_results(discover.get("results", []), limit=limit)
    return [c for c in cards if c.tmdb_id != tmdb_id]


# ---------- TF-IDF ONLY (debug/useful) ----------
@app.get("/recommend/tfidf")
async def recommend_tfidf(
    title: str = Query(..., min_length=1),
    top_n: int = Query(10, ge=1, le=50),
):
    recs = tfidf_recommend_titles(title, top_n=top_n)
    return [{"title": t, "score": s} for t, s in recs]


# ---------- BUNDLE: Details + TF-IDF recs + Genre recs ----------
@app.get("/movie/search", response_model=SearchBundleResponse)
async def search_bundle(
    query: str = Query(..., min_length=1),
    tfidf_top_n: int = Query(12, ge=1, le=30),
    genre_limit: int = Query(12, ge=1, le=30),
):
    """
    Selects the BEST TMDB match for the query and returns:
      - movie details
      - TF-IDF recommendations (local) + posters
      - Genre recommendations (TMDB) + posters
    For MULTIPLE matches use /tmdb/search.
    """
    best = await tmdb_search_first(query)
    if not best:
        raise HTTPException(
            status_code=404, detail=f"No TMDB movie found for query: {query}"
        )

    tmdb_id = int(best["id"])
    details = await tmdb_movie_details(tmdb_id)

    # 1) TF-IDF recommendations (never crash endpoint)
    recs: List[Tuple[str, float]] = []
    try:
        recs = tfidf_recommend_titles(details.title, top_n=tfidf_top_n)
    except Exception:
        try:
            recs = tfidf_recommend_titles(query, top_n=tfidf_top_n)
        except Exception:
            recs = []

    # Fetch all posters CONCURRENTLY (was sequential = very slow)
    cards = await asyncio.gather(*(attach_tmdb_card_by_title(t) for t, _ in recs))
    tfidf_items = [
        TFIDFRecItem(title=t, score=s, tmdb=c) for (t, s), c in zip(recs, cards)
    ]

    # 2) Genre recommendations (TMDB discover by first genre)
    genre_recs: List[TMDBMovieCard] = []
    if details.genres:
        genre_id = details.genres[0]["id"]
        discover = await tmdb_get(
            "/discover/movie",
            {
                "with_genres": genre_id,
                "language": "en-US",
                "sort_by": "popularity.desc",
                "page": 1,
            },
        )
        genre_cards = await tmdb_cards_from_results(
            discover.get("results", []), limit=genre_limit
        )
        genre_recs = [c for c in genre_cards if c.tmdb_id != details.tmdb_id]

    return SearchBundleResponse(
        query=query,
        movie_details=details,
        tfidf_recommendations=tfidf_items,
        genre_recommendations=genre_recs,
    )
