"""Publisher - upload a finished reel straight to YouTube Shorts, TikTok, Instagram Reels and Facebook Reels,
with its caption and hashtags.

Every platform needs the creator's OWN developer app (free), because the platforms don't allow one shared key:
    YouTube    Google Cloud "Desktop app" OAuth client  -> sign in once in the browser
    TikTok     TikTok for Developers app (Desktop, Login Kit + Content Posting API) -> sign in once
    Instagram  Meta app + a Facebook Page linked to an Instagram professional account -> paste a token once
    Facebook   the same Meta token (Page Reels)
Tokens are stored in accounts.dat, encrypted with Windows DPAPI so only this Windows user can read them.
Only the Python standard library is used for the web requests.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

from .utils import APP_DIR, PipelineError, probe

ACCOUNTS_FILE = APP_DIR / "accounts.dat"
GRAPH = "https://graph.facebook.com/v27.0"
PLATFORMS = ("youtube", "tiktok", "instagram", "facebook")
Progress = Callable[[str, float, str], None]


class PublishError(RuntimeError):
    pass


# --------------------------------------------------------------------------- secure storage (DPAPI)

def _dpapi(data: bytes, protect: bool) -> bytes:
    if os.name != "nt":
        return data
    import ctypes
    from ctypes import wintypes

    class BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    buf = ctypes.create_string_buffer(data, len(data))
    blob_in = BLOB(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    blob_out = BLOB()
    fn = ctypes.windll.crypt32.CryptProtectData if protect else ctypes.windll.crypt32.CryptUnprotectData
    ok = fn(ctypes.byref(blob_in), None, None, None, None, 0x01, ctypes.byref(blob_out))   # UI_FORBIDDEN
    if not ok:
        raise PublishError("Windows could not " + ("encrypt" if protect else "decrypt") + " the saved accounts.")
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(blob_out.pbData)


def load_accounts() -> dict:
    if not ACCOUNTS_FILE.exists():
        return {}
    try:
        raw = ACCOUNTS_FILE.read_bytes()
        return json.loads(_dpapi(base64.b64decode(raw), protect=False).decode("utf-8"))
    except Exception:
        return {}


def save_accounts(acc: dict) -> None:
    data = json.dumps(acc).encode("utf-8")
    tmp = ACCOUNTS_FILE.with_suffix(".tmp")
    tmp.write_bytes(base64.b64encode(_dpapi(data, protect=True)))
    os.replace(tmp, ACCOUNTS_FILE)


def update_account(platform: str, **fields) -> dict:
    acc = load_accounts()
    cur = acc.get(platform, {})
    cur.update({k: v for k, v in fields.items() if v is not None})
    acc[platform] = cur
    save_accounts(acc)
    return cur


def remove_account(platform: str, keep_app: bool = True) -> None:
    acc = load_accounts()
    cur = acc.get(platform, {})
    if keep_app:   # forget the login but remember the app keys the creator typed
        cur = {k: v for k, v in cur.items() if k in ("client_id", "client_secret", "client_key", "app_id", "app_secret")}
        acc[platform] = cur
    else:
        acc.pop(platform, None)
    save_accounts(acc)


def public_status() -> dict:
    """What the window may show: no secrets."""
    acc = load_accounts()
    yt, tt, meta = acc.get("youtube", {}), acc.get("tiktok", {}), acc.get("meta", {})
    page = next((p for p in meta.get("pages", []) if p.get("id") == meta.get("page_id")), None)
    return {
        "youtube": {"configured": bool(yt.get("client_id")), "connected": bool(yt.get("refresh_token")),
                    "name": yt.get("channel", ""), "client_id": yt.get("client_id", "")},
        "tiktok": {"configured": bool(tt.get("client_key")), "connected": bool(tt.get("refresh_token")),
                   "name": tt.get("nickname", ""), "client_key": tt.get("client_key", "")},
        "facebook": {"configured": bool(meta.get("pages")), "connected": bool(page),
                     "name": page.get("name", "") if page else ""},
        "instagram": {"configured": bool(meta.get("pages")), "connected": bool(page and page.get("ig_id")),
                      "name": ("@" + page["ig_username"]) if page and page.get("ig_username") else ""},
        "pages": [{"id": p["id"], "name": p.get("name", ""), "ig": p.get("ig_username", "")} for p in meta.get("pages", [])],
        "page_id": meta.get("page_id", ""),
    }


# --------------------------------------------------------------------------- http

def _http(method: str, url: str, *, form: dict | None = None, body: bytes | None = None, json_body=None,
          headers: dict | None = None, stream=None, timeout: float = 120) -> tuple[int, dict, bytes]:
    hdrs = dict(headers or {})
    data = None
    if form is not None:
        data = urllib.parse.urlencode(form).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/x-www-form-urlencoded")
    elif json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json; charset=UTF-8")
    elif body is not None:
        data = body
    elif stream is not None:
        data = stream
    req = urllib.request.Request(url, data=data, method=method, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers.items()), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers.items()) if e.headers else {}, e.read() or b""
    except urllib.error.URLError as e:
        raise PublishError(f"Kunne ikke forbinde ({e.reason}). Tjek internettet.") from e


def _json(raw: bytes) -> dict:
    try:
        return json.loads(raw.decode("utf-8") or "{}")
    except ValueError:
        return {}


def _err(platform: str, status: int, raw: bytes) -> PublishError:
    j = _json(raw)
    msg = ""
    e = j.get("error")
    if isinstance(e, dict):
        msg = e.get("message") or e.get("error_user_msg") or e.get("code") or ""
    elif isinstance(e, str):
        msg = j.get("error_description") or e
    if not msg:
        msg = raw.decode("utf-8", "replace")[:300]
    return PublishError(f"{platform} svarede {status}: {msg}")


class _ProgressFile:
    """File-like object for urllib that reports how much has been sent."""

    def __init__(self, path: Path, start: int, length: int, cb: Callable[[int], None] | None):
        self.f = path.open("rb")
        self.f.seek(start)
        self.left = length
        self.sent = 0
        self.cb = cb

    def read(self, n: int = 1 << 16) -> bytes:
        if self.left <= 0:
            return b""
        chunk = self.f.read(min(n if n and n > 0 else 1 << 16, self.left, 1 << 20))
        self.left -= len(chunk)
        self.sent += len(chunk)
        if self.cb:
            self.cb(self.sent)
        return chunk

    def close(self) -> None:
        self.f.close()


def _pkce(hex_challenge: bool = False) -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)[:96]
    digest = hashlib.sha256(verifier.encode("ascii"))
    if hex_challenge:                                   # TikTok desktop wants the hex digest
        return verifier, digest.hexdigest()
    return verifier, base64.urlsafe_b64encode(digest.digest()).rstrip(b"=").decode("ascii")


# --------------------------------------------------------------------------- sign-in (OAuth)

PENDING: dict[str, dict] = {}      # state -> {platform, verifier, redirect}


def start_login(platform: str, redirect: str) -> str:
    """Returns the URL to open in the creator's browser."""
    acc = load_accounts()
    state = secrets.token_urlsafe(24)
    if platform == "youtube":
        cid = acc.get("youtube", {}).get("client_id")
        if not cid:
            raise PublishError("Indtast først dit Google Client ID og Client secret.")
        verifier, challenge = _pkce()
        PENDING[state] = {"platform": platform, "verifier": verifier, "redirect": redirect, "t": time.time()}
        return "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode({
            "client_id": cid, "redirect_uri": redirect, "response_type": "code",
            "scope": "https://www.googleapis.com/auth/youtube.upload https://www.googleapis.com/auth/youtube.readonly",
            "access_type": "offline", "prompt": "consent", "code_challenge": challenge,
            "code_challenge_method": "S256", "state": state})
    if platform == "tiktok":
        key = acc.get("tiktok", {}).get("client_key")
        if not key:
            raise PublishError("Indtast først din TikTok Client key og Client secret.")
        verifier, challenge = _pkce(hex_challenge=True)
        PENDING[state] = {"platform": platform, "verifier": verifier, "redirect": redirect, "t": time.time()}
        return "https://www.tiktok.com/v2/auth/authorize/?" + urllib.parse.urlencode({
            "client_key": key, "response_type": "code", "scope": "user.info.basic,video.publish,video.upload",
            "redirect_uri": redirect, "state": state, "code_challenge": challenge,
            "code_challenge_method": "S256"})
    raise PublishError(f"Ukendt platform: {platform}")


def finish_login(state: str, code: str) -> str:
    """Called by the local callback page. Returns the platform name that is now connected."""
    p = PENDING.pop(state, None)
    if not p or time.time() - p["t"] > 1800:
        raise PublishError("Login-linket er udløbet. Prøv at forbinde igen.")
    acc = load_accounts()
    if p["platform"] == "youtube":
        yt = acc.get("youtube", {})
        st, _, raw = _http("POST", "https://oauth2.googleapis.com/token", form={
            "client_id": yt.get("client_id", ""), "client_secret": yt.get("client_secret", ""), "code": code,
            "code_verifier": p["verifier"], "grant_type": "authorization_code", "redirect_uri": p["redirect"]})
        j = _json(raw)
        if st != 200 or not j.get("access_token"):
            raise _err("Google", st, raw)
        name = ""
        st2, _, raw2 = _http("GET", "https://www.googleapis.com/youtube/v3/channels?part=snippet&mine=true",
                             headers={"Authorization": f"Bearer {j['access_token']}"})
        if st2 == 200:
            items = _json(raw2).get("items") or []
            name = items[0]["snippet"]["title"] if items else ""
        update_account("youtube", access_token=j["access_token"], refresh_token=j.get("refresh_token") or yt.get("refresh_token"),
                       expires_at=time.time() + int(j.get("expires_in", 3600)) - 60, channel=name)
        return "youtube"
    if p["platform"] == "tiktok":
        tt = acc.get("tiktok", {})
        st, _, raw = _http("POST", "https://open.tiktokapis.com/v2/oauth/token/", form={
            "client_key": tt.get("client_key", ""), "client_secret": tt.get("client_secret", ""),
            "code": urllib.parse.unquote(code), "grant_type": "authorization_code", "redirect_uri": p["redirect"],
            "code_verifier": p["verifier"]})
        j = _json(raw)
        if st != 200 or not j.get("access_token"):
            raise _err("TikTok", st, raw)
        name = ""
        st2, _, raw2 = _http("GET", "https://open.tiktokapis.com/v2/user/info/?fields=open_id,display_name",
                             headers={"Authorization": f"Bearer {j['access_token']}"})
        if st2 == 200:
            name = ((_json(raw2).get("data") or {}).get("user") or {}).get("display_name", "")
        update_account("tiktok", access_token=j["access_token"], refresh_token=j.get("refresh_token"),
                       expires_at=time.time() + int(j.get("expires_in", 7200)) - 60,
                       refresh_expires_at=time.time() + int(j.get("refresh_expires_in", 0) or 0),
                       open_id=j.get("open_id"), nickname=name)
        return "tiktok"
    raise PublishError("Ukendt login")


def _token(platform: str) -> str:
    """A fresh access token (refreshes it when it is about to run out)."""
    acc = load_accounts()
    a = acc.get(platform, {})
    if not a.get("refresh_token"):
        raise PublishError(f"{platform.capitalize()} er ikke forbundet endnu (Konti).")
    if a.get("access_token") and time.time() < float(a.get("expires_at", 0)):
        return a["access_token"]
    if platform == "youtube":
        st, _, raw = _http("POST", "https://oauth2.googleapis.com/token", form={
            "client_id": a.get("client_id", ""), "client_secret": a.get("client_secret", ""),
            "grant_type": "refresh_token", "refresh_token": a["refresh_token"]})
        j = _json(raw)
        if st != 200 or not j.get("access_token"):
            if j.get("error") == "invalid_grant":
                remove_account("youtube")
                raise PublishError("YouTube-login er udløbet (Google-apps i 'Testing' logger ud efter 7 dage). "
                                   "Forbind YouTube igen under Konti.")
            raise _err("Google", st, raw)
        update_account("youtube", access_token=j["access_token"], expires_at=time.time() + int(j.get("expires_in", 3600)) - 60)
        return j["access_token"]
    if platform == "tiktok":
        st, _, raw = _http("POST", "https://open.tiktokapis.com/v2/oauth/token/", form={
            "client_key": a.get("client_key", ""), "client_secret": a.get("client_secret", ""),
            "grant_type": "refresh_token", "refresh_token": a["refresh_token"]})
        j = _json(raw)
        if st != 200 or not j.get("access_token"):
            remove_account("tiktok")
            raise PublishError("TikTok-login er udløbet. Forbind TikTok igen under Konti.")
        update_account("tiktok", access_token=j["access_token"], refresh_token=j.get("refresh_token") or a["refresh_token"],
                       expires_at=time.time() + int(j.get("expires_in", 7200)) - 60)
        return j["access_token"]
    raise PublishError("Ukendt platform")


# --------------------------------------------------------------------------- Meta (Facebook Page + Instagram)

def connect_meta(user_token: str, app_id: str = "", app_secret: str = "") -> dict:
    """Token pasted from the Graph API Explorer -> list of Pages (with their linked Instagram accounts).
    With the app id + secret the token is first made long-lived, so the Page tokens never expire."""
    tok = user_token.strip()
    if app_id and app_secret:
        st, _, raw = _http("GET", f"{GRAPH}/oauth/access_token?" + urllib.parse.urlencode({
            "grant_type": "fb_exchange_token", "client_id": app_id.strip(), "client_secret": app_secret.strip(),
            "fb_exchange_token": tok}))
        j = _json(raw)
        if st == 200 and j.get("access_token"):
            tok = j["access_token"]
        else:
            raise _err("Facebook", st, raw)
    st, _, raw = _http("GET", f"{GRAPH}/me/accounts?" + urllib.parse.urlencode({
        "fields": "id,name,access_token,instagram_business_account{id,username}", "limit": "50", "access_token": tok}))
    if st != 200:
        raise _err("Facebook", st, raw)
    pages = []
    for pg in _json(raw).get("data") or []:
        ig = pg.get("instagram_business_account") or {}
        pages.append({"id": pg.get("id"), "name": pg.get("name", ""), "token": pg.get("access_token", ""),
                      "ig_id": ig.get("id", ""), "ig_username": ig.get("username", "")})
    if not pages:
        raise PublishError("Tokenet giver ikke adgang til nogen Facebook-side. Vælg tilladelserne pages_show_list, "
                           "pages_read_engagement, pages_manage_posts, instagram_basic og instagram_content_publish.")
    acc = load_accounts()
    meta = acc.get("meta", {})
    meta.update({"pages": pages, "app_id": app_id.strip() or meta.get("app_id", ""),
                 "app_secret": app_secret.strip() or meta.get("app_secret", "")})
    if meta.get("page_id") not in [p["id"] for p in pages]:
        meta["page_id"] = next((p["id"] for p in pages if p["ig_id"]), pages[0]["id"])
    acc["meta"] = meta
    save_accounts(acc)
    return public_status()


def choose_page(page_id: str) -> None:
    acc = load_accounts()
    meta = acc.get("meta", {})
    if page_id in [p["id"] for p in meta.get("pages", [])]:
        meta["page_id"] = page_id
        acc["meta"] = meta
        save_accounts(acc)


def _page() -> dict:
    meta = load_accounts().get("meta", {})
    page = next((p for p in meta.get("pages", []) if p.get("id") == meta.get("page_id")), None)
    if not page:
        raise PublishError("Facebook/Instagram er ikke forbundet endnu (Konti).")
    return page


def _rupload(url: str, token: str, video: Path, label: str, progress: Progress | None) -> None:
    size = video.stat().st_size
    pf = _ProgressFile(video, 0, size, (lambda n: progress(label, 10 + 70 * n / size, "Uploader…")) if progress else None)
    try:
        st, _, raw = _http("POST", url, stream=pf, timeout=1800, headers={
            "Authorization": f"OAuth {token}", "offset": "0", "file_size": str(size),
            "Content-Length": str(size), "Content-Type": "application/octet-stream"})
    finally:
        pf.close()
    if st != 200 or not _json(raw).get("success", True):
        raise _err(label.capitalize(), st, raw)


def upload_instagram(video: Path, caption: str, progress: Progress | None = None, share_to_feed: bool = True) -> dict:
    page = _page()
    if not page.get("ig_id"):
        raise PublishError("Siden har ingen Instagram-konto koblet på. Kobl en Instagram professionel konto til "
                           "Facebook-siden og forbind igen.")
    tok, ig = page["token"], page["ig_id"]
    if progress:
        progress("instagram", 3, "Forbereder…")
    st, _, raw = _http("POST", f"{GRAPH}/{ig}/media", form={
        "media_type": "REELS", "upload_type": "resumable", "caption": caption[:2200],
        "share_to_feed": "true" if share_to_feed else "false", "access_token": tok})
    j = _json(raw)
    if st != 200 or not j.get("id"):
        raise _err("Instagram", st, raw)
    cid = j["id"]
    _rupload(j.get("uri") or f"https://rupload.facebook.com/ig-api-upload/v27.0/{cid}", tok, video, "instagram", progress)
    for k in range(60):                                   # Instagram processes the video (up to ~5 min)
        if progress:
            progress("instagram", 82 + min(12, k * 0.4), "Instagram behandler videoen…")
        st, _, raw = _http("GET", f"{GRAPH}/{cid}?fields=status_code,status&access_token={urllib.parse.quote(tok)}")
        code = _json(raw).get("status_code")
        if code == "FINISHED":
            break
        if code in ("ERROR", "EXPIRED"):
            raise PublishError(f"Instagram kunne ikke behandle videoen: {_json(raw).get('status', code)}")
        time.sleep(5)
    else:
        raise PublishError("Instagram blev ikke færdig med videoen i tide. Prøv igen om lidt.")
    st, _, raw = _http("POST", f"{GRAPH}/{ig}/media_publish", form={"creation_id": cid, "access_token": tok})
    j = _json(raw)
    if st != 200 or not j.get("id"):
        raise _err("Instagram", st, raw)
    url = ""
    st, _, raw = _http("GET", f"{GRAPH}/{j['id']}?fields=permalink&access_token={urllib.parse.quote(tok)}")
    if st == 200:
        url = _json(raw).get("permalink", "")
    return {"ok": True, "url": url, "message": "Lagt op på Instagram"}


def upload_facebook(video: Path, caption: str, progress: Progress | None = None) -> dict:
    page = _page()
    dur = probe(video).duration
    if dur > 90.5:
        raise PublishError(f"Facebook Reels må højst vare 90 sekunder (din er {dur:.0f}s).")
    tok, pid = page["token"], page["id"]
    if progress:
        progress("facebook", 3, "Forbereder…")
    st, _, raw = _http("POST", f"{GRAPH}/{pid}/video_reels", form={"upload_phase": "start", "access_token": tok})
    j = _json(raw)
    if st != 200 or not j.get("video_id"):
        raise _err("Facebook", st, raw)
    vid = j["video_id"]
    _rupload(j.get("upload_url") or f"https://rupload.facebook.com/video-upload/v27.0/{vid}", tok, video, "facebook", progress)
    if progress:
        progress("facebook", 85, "Udgiver…")
    st, _, raw = _http("POST", f"{GRAPH}/{pid}/video_reels", form={
        "upload_phase": "finish", "video_id": vid, "video_state": "PUBLISHED", "description": caption[:5000],
        "access_token": tok})
    if st != 200 or not _json(raw).get("success", True):
        raise _err("Facebook", st, raw)
    for _ in range(24):
        st, _, raw = _http("GET", f"{GRAPH}/{vid}?fields=status&access_token={urllib.parse.quote(tok)}")
        vs = ((_json(raw).get("status") or {}).get("video_status") or "")
        if vs in ("ready", "published") or vs == "":
            break
        if vs == "error":
            raise PublishError("Facebook kunne ikke behandle videoen.")
        time.sleep(5)
    return {"ok": True, "url": f"https://www.facebook.com/reel/{vid}", "message": "Lagt op på Facebook"}


# --------------------------------------------------------------------------- YouTube

def upload_youtube(video: Path, title: str, description: str, tags: list[str], privacy: str = "public",
                   progress: Progress | None = None) -> dict:
    tok = _token("youtube")
    clean = lambda t: re.sub(r"[<>]", "", t or "")     # noqa: E731 - YouTube refuses < and >
    title = clean(title).strip()[:100] or "Short"
    desc = clean(description)
    if "#shorts" not in desc.lower():
        desc = (desc + "\n\n#Shorts").strip()
    tags_out, total = [], 0
    for t in tags:
        t = clean(t.lstrip("#")).strip()
        if t and total + len(t) + 1 <= 450:
            tags_out.append(t)
            total += len(t) + 1
    size = video.stat().st_size
    meta = {"snippet": {"title": title, "description": desc[:5000], "tags": tags_out, "categoryId": "22"},
            "status": {"privacyStatus": privacy if privacy in ("public", "unlisted", "private") else "public",
                       "selfDeclaredMadeForKids": False, "containsSyntheticMedia": False},
            "paidProductPlacementDetails": {"hasPaidProductPlacement": False}}
    if progress:
        progress("youtube", 3, "Forbereder…")
    st, hdrs, raw = _http("POST", "https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable"
                          "&part=snippet,status,paidProductPlacementDetails", json_body=meta, headers={
                              "Authorization": f"Bearer {tok}", "X-Upload-Content-Length": str(size),
                              "X-Upload-Content-Type": "video/mp4"})
    loc = hdrs.get("Location") or hdrs.get("location")
    if st != 200 or not loc:
        raise _err("YouTube", st, raw)
    chunk = 8 * 1024 * 1024                    # a multiple of 256 KB
    start = 0
    tries = 0
    while start < size:
        n = min(chunk, size - start)
        pf = _ProgressFile(video, start, n, (lambda s0: (lambda k: progress("youtube", 5 + 90 * (s0 + k) / size,
                                                                            "Uploader…")))(start) if progress else None)
        try:
            st, hdrs, raw = _http("PUT", loc, stream=pf, timeout=1800, headers={
                "Content-Length": str(n), "Content-Type": "video/mp4",
                "Content-Range": f"bytes {start}-{start + n - 1}/{size}"})
        finally:
            pf.close()
        if st in (200, 201):
            vid = _json(raw).get("id", "")
            return {"ok": True, "url": f"https://youtube.com/shorts/{vid}" if vid else "",
                    "message": "Lagt op på YouTube" + (" (privat)" if privacy == "private" else "")}
        if st == 308:
            rng = hdrs.get("Range") or hdrs.get("range") or ""
            m = re.search(r"bytes=0-(\d+)", rng)
            start = int(m.group(1)) + 1 if m else start + n
            tries = 0
            continue
        if st in (500, 502, 503, 504) and tries < 5:
            tries += 1
            time.sleep(2 ** tries)
            continue
        raise _err("YouTube", st, raw)
    raise PublishError("YouTube-upload stoppede uventet.")


# --------------------------------------------------------------------------- TikTok

def tiktok_creator() -> dict:
    """Nickname, allowed privacy levels and max length (the window must show them before posting)."""
    tok = _token("tiktok")
    st, _, raw = _http("POST", "https://open.tiktokapis.com/v2/post/publish/creator_info/query/",
                       json_body={}, headers={"Authorization": f"Bearer {tok}"})
    j = _json(raw)
    if st != 200 or (j.get("error") or {}).get("code") not in (None, "ok"):
        raise _err("TikTok", st, raw)
    d = j.get("data") or {}
    return {"nickname": d.get("creator_nickname", ""), "privacy": d.get("privacy_level_options") or [],
            "max_seconds": d.get("max_video_post_duration_sec"), "comment_disabled": d.get("comment_disabled", False),
            "duet_disabled": d.get("duet_disabled", False), "stitch_disabled": d.get("stitch_disabled", False)}


def upload_tiktok(video: Path, caption: str, mode: str = "inbox", privacy: str | None = None,
                  allow_comments: bool = True, allow_duet: bool = False, allow_stitch: bool = False,
                  progress: Progress | None = None) -> dict:
    """mode "inbox": the video lands in TikTok's inbox/drafts and you post it from the app (works for every app).
    mode "direct": posted straight away with the caption (apps that TikTok has not audited can only post privately)."""
    tok = _token("tiktok")
    size = video.stat().st_size
    if size <= 64 * 1024 * 1024:
        csize, count = size, 1
    else:
        csize = 10 * 1024 * 1024
        count = size // csize
    source = {"source": "FILE_UPLOAD", "video_size": size, "chunk_size": csize, "total_chunk_count": count}
    if progress:
        progress("tiktok", 3, "Forbereder…")
    if mode == "direct":
        if not privacy:
            raise PublishError("Vælg hvem der må se videoen på TikTok.")
        body = {"post_info": {"title": caption[:2200], "privacy_level": privacy, "disable_comment": not allow_comments,
                              "disable_duet": not allow_duet, "disable_stitch": not allow_stitch,
                              "video_cover_timestamp_ms": 1000}, "source_info": source}
        url = "https://open.tiktokapis.com/v2/post/publish/video/init/"
    else:
        body = {"source_info": source}
        url = "https://open.tiktokapis.com/v2/post/publish/inbox/video/init/"
    st, _, raw = _http("POST", url, json_body=body, headers={"Authorization": f"Bearer {tok}"})
    j = _json(raw)
    data = j.get("data") or {}
    if st != 200 or not data.get("upload_url"):
        e = (j.get("error") or {}).get("code", "")
        if e == "unaudited_client_can_only_post_to_private_accounts":
            raise PublishError("Din TikTok-app er ikke godkendt endnu, så den kan kun poste til en privat konto. "
                               "Brug 'Send til TikTok-indbakken' i stedet, eller gør kontoen privat.")
        raise _err("TikTok", st, raw)
    up, pub = data["upload_url"], data.get("publish_id")
    for k in range(count):
        a = k * csize
        n = size - a if k == count - 1 else csize
        pf = _ProgressFile(video, a, n, (lambda a0: (lambda m: progress("tiktok", 5 + 80 * (a0 + m) / size, "Uploader…")))(a)
                           if progress else None)
        try:
            st, _, raw = _http("PUT", up, stream=pf, timeout=1800, headers={
                "Content-Type": "video/mp4", "Content-Length": str(n), "Content-Range": f"bytes {a}-{a + n - 1}/{size}"})
        finally:
            pf.close()
        if st not in (200, 201, 206):
            raise _err("TikTok", st, raw)
    for k in range(40):
        if progress:
            progress("tiktok", 86 + min(12, k * 0.5), "TikTok behandler videoen…")
        st, _, raw = _http("POST", "https://open.tiktokapis.com/v2/post/publish/status/fetch/",
                           json_body={"publish_id": pub}, headers={"Authorization": f"Bearer {tok}"})
        d = _json(raw).get("data") or {}
        s = d.get("status", "")
        if s == "PUBLISH_COMPLETE":
            return {"ok": True, "url": "", "message": "Lagt op på TikTok"}
        if s == "SEND_TO_USER_INBOX":
            return {"ok": True, "url": "", "message": "Sendt til din TikTok-indbakke: åbn TikTok-appen for at "
                                                      "sætte teksten ind og poste den"}
        if s == "FAILED":
            raise PublishError(f"TikTok afviste videoen: {d.get('fail_reason', 'ukendt grund')}")
        time.sleep(4)
    return {"ok": True, "url": "", "message": "Uploadet til TikTok (behandles stadig)"}


# --------------------------------------------------------------------------- one reel -> everywhere

def post_text(folder: Path) -> dict:
    """Title, description and hashtags of a finished reel (edit_plan.json, else post.txt)."""
    title, desc, tags = "", "", []
    try:
        plan = json.loads((folder / "edit_plan.json").read_text(encoding="utf-8"))
        title, desc, tags = plan.get("title") or "", plan.get("description") or "", plan.get("hashtags") or []
    except (OSError, ValueError):
        pass
    if not (title or desc):
        try:
            lines = (folder / "post.txt").read_text(encoding="utf-8").splitlines()
            for i, ln in enumerate(lines):
                if ln.startswith("TITLE:"):
                    title = ln[6:].strip()
                if ln.strip() == "CAPTION:" and i + 1 < len(lines):
                    desc = lines[i + 1].strip()
                    if i + 3 < len(lines) and lines[i + 3].startswith("#"):
                        tags = lines[i + 3].split()
        except OSError:
            pass
    return {"title": title, "description": desc, "hashtags": [t if t.startswith("#") else "#" + t for t in tags if t]}


def publish_folder(folder: Path, platforms: list[str], caption: str | None = None, title: str | None = None,
                   privacy: str = "public", tiktok_mode: str = "inbox", tiktok_privacy: str | None = None,
                   allow_comments: bool = True, progress: Progress | None = None) -> dict:
    folder = Path(folder)
    video = folder / "reel.mp4"
    if not video.exists():
        raise PipelineError(f"No reel.mp4 in {folder}")
    pt = post_text(folder)
    tags = pt["hashtags"]
    caption = caption if caption is not None else (pt["description"] + ("\n\n" + " ".join(tags) if tags else "")).strip()
    tags_in_caption = re.findall(r"#\w+", caption, flags=re.UNICODE) or tags
    title = (title or pt["title"] or caption.split("\n")[0])[:100]
    out: dict[str, dict] = {}
    for p in platforms:
        try:
            if p == "youtube":
                body = re.sub(r"\s*(#\w+\s*)+$", "", caption, flags=re.UNICODE).strip()
                out[p] = upload_youtube(video, title, (body + "\n\n" + " ".join(tags_in_caption)).strip(),
                                        tags_in_caption, privacy, progress)
            elif p == "tiktok":
                out[p] = upload_tiktok(video, caption, tiktok_mode, tiktok_privacy, allow_comments, progress=progress)
            elif p == "instagram":
                out[p] = upload_instagram(video, caption, progress)
            elif p == "facebook":
                out[p] = upload_facebook(video, caption, progress)
            else:
                out[p] = {"ok": False, "message": "Ukendt platform"}
        except (PublishError, PipelineError) as e:
            out[p] = {"ok": False, "message": str(e)}
        except Exception as e:  # never let one platform stop the others
            out[p] = {"ok": False, "message": f"Uventet fejl: {type(e).__name__}: {str(e)[:200]}"}
        if progress:
            progress(p, 100, out[p]["message"])
    log_file = folder / "published.json"
    try:
        old = json.loads(log_file.read_text(encoding="utf-8")) if log_file.exists() else []
    except ValueError:
        old = []
    old.append({"time": time.strftime("%Y-%m-%d %H:%M"), "results": out})
    log_file.write_text(json.dumps(old, indent=1, ensure_ascii=False), encoding="utf-8")
    return out
