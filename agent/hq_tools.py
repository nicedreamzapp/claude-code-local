"""HQ toolbox — the tools every model gets, local or cloud.

agent.py merges HQ_TOOLS into its own list and HQ_DISPATCH into its dispatch
table. Kept in its own file so the cloud path can load the same tools later
instead of growing a second copy.

Browser tools go through browser-broker (127.0.0.1:9223), never straight to
CDP: the agent works in its own hidden tab in Matt's real, logged-in Brave and
never touches the tab he is reading. One leased tab per session, released on
exit. Putting a page in front of Matt is BrowserShow, which queues through the
broker like bb-show does.
"""
import atexit
import base64
import json
import os
import sys
import tempfile
import time

WIN = os.name == "nt"   # the shop PC (2026-10-16): same tools, Windows paths
APPDATA = os.environ.get("APPDATA", "")
sys.path.insert(0, os.path.join(APPDATA, "ineedhemp", "browser-broker") if WIN
                else os.path.expanduser("~/Scripts/browser-agent/broker"))

OWNER = os.environ.get("AGENT_LEASE_NAME") or "local-agent"
PAGE_TEXT_LIMIT = 6000   # chars of page text handed back — small models drown in more
MAX_ELEMENTS = 60

_tab = None      # broker_client.Tab
_lease_cm = None  # the lease() context manager holding it


def _tab_or_open(url=None):
    """The session's one leased tab, opened on first use."""
    global _tab, _lease_cm
    if _tab is not None:
        return _tab
    import broker_client
    _lease_cm = broker_client.lease(OWNER, url=url or "about:blank",
                                    purpose="local model browsing", hidden=True)
    _tab = _lease_cm.__enter__()
    _tab.send("Page.enable")
    _tab.send("Runtime.enable")
    return _tab


def _release():
    global _tab, _lease_cm
    if _lease_cm is not None:
        try:
            _lease_cm.__exit__(None, None, None)
        except Exception:
            pass
    _tab = _lease_cm = None


atexit.register(_release)


def _wait_loaded(tab, timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        try:
            if tab.eval("document.readyState") == "complete":
                time.sleep(0.6)  # let scripts paint the first content
                return
        except Exception:
            pass
        time.sleep(0.4)


# One label rule for both the list the model sees and the lookup when it says
# "click Search", or a name it read off the list would not resolve.
_LABEL_FN = ("(el => (el.innerText || el.value || el.getAttribute('aria-label') ||"
             " el.getAttribute('placeholder') || el.getAttribute('title') ||"
             " el.getAttribute('name') || el.getAttribute('alt') || '').trim().replace(/\\s+/g, ' '))")

# Numbers every visible clickable/typeable element so the model can say
# "click 7" instead of writing a CSS selector. Numbers are stamped on the
# elements themselves (data-hq-n) so a later click finds the same one.
_SCAN_JS = r"""
(() => {
  const sel = 'a[href],button,input:not([type=hidden]),textarea,select,' +
              '[role=button],[role=link],[role=tab],[role=menuitem],[role=checkbox],' +
              '[contenteditable=true],[onclick]';
  document.querySelectorAll('[data-hq-n]').forEach(e => e.removeAttribute('data-hq-n'));
  const out = []; let n = 0;
  for (const el of document.querySelectorAll(sel)) {
    const r = el.getBoundingClientRect();
    const st = getComputedStyle(el);
    if (r.width < 2 || r.height < 2 || st.visibility === 'hidden' || st.display === 'none') continue;
    n += 1; el.setAttribute('data-hq-n', n);
    const tag = el.tagName.toLowerCase();
    const kind = tag === 'input' ? (el.type || 'text') : (el.getAttribute('role') || tag);
    let label = __LABEL__(el);
    if (!label && tag === 'a') label = el.getAttribute('href') || '';
    out.push(`[${n}] ${kind} "${label.slice(0, 70)}"`);
    if (n >= %d) break;
  }
  return out.join('\n');
})()
""".replace("__LABEL__", _LABEL_FN) % MAX_ELEMENTS


def _page_report(tab):
    title = tab.eval("document.title") or ""
    url = tab.eval("location.href") or ""
    text = tab.eval("document.body ? document.body.innerText : ''") or ""
    text = "\n".join(l.strip() for l in text.splitlines() if l.strip())
    if len(text) > PAGE_TEXT_LIMIT:
        text = text[:PAGE_TEXT_LIMIT] + f"\n... [{len(text) - PAGE_TEXT_LIMIT} more chars, use BrowserRead with find= to search]"
    elements = tab.eval(_SCAN_JS) or "(nothing clickable found)"
    return f"TITLE: {title}\nURL: {url}\n\nPAGE TEXT:\n{text}\n\nCLICKABLE (use the number):\n{elements}"


def _find(tab, target):
    """Resolve a target (element number, or visible text) to its center point."""
    target = str(target).strip()
    if target.isdigit():
        q = f"document.querySelector('[data-hq-n=\"{target}\"]')"
    else:
        needle = json.dumps(target.lower())
        q = ("(() => { const t = %s; const L = %s;"
             " const els = [...document.querySelectorAll('[data-hq-n]')];"
             # what a field holds is not its name: a search box containing
             # "divine tribe v5" must not win a click on the "Divine Tribe V5" link
             " const isField = e => e.matches('textarea,input:not([type=submit]):not([type=button])');"
             " const all = [...els.filter(e => !isField(e)), ...els.filter(isField)];"
             " const lab = e => L(e).toLowerCase();"
             " return all.find(e => lab(e) === t) || all.find(e => lab(e).startsWith(t)) ||"
             " all.find(e => lab(e).includes(t)); })()") % (needle, _LABEL_FN)
    pos = tab.eval(
        "(() => { const el = %s; if (!el) return null; window.__hqTarget = el; el.scrollIntoView({block:'center'});"
        " const r = el.getBoundingClientRect(); return [r.x + r.width/2, r.y + r.height/2]; })()" % q)
    if not pos:
        raise LookupError(f"no element matching {target!r} — run BrowserRead to get fresh numbers")
    return pos


def _click_at(tab, x, y):
    # A real mouse click (trusted) first: file pickers, menus and many React
    # buttons ignore synthetic clicks. But a hidden broker window often never
    # receives mouse input at all (seen 2026-10-16), so count whether the click
    # arrived and, only if it did not, click the element from inside the page.
    tab.eval("window.__hqClicks = 0; if (!window.__hqListen) { window.__hqListen = 1;"
             " document.addEventListener('mousedown', () => window.__hqClicks++, true); }")
    tab.send("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)
    for kind in ("mousePressed", "mouseReleased"):
        tab.send("Input.dispatchMouseEvent", type=kind, x=x, y=y,
                 button="left", clickCount=1)
    time.sleep(0.2)
    try:
        arrived = tab.eval("window.__hqClicks")
    except Exception:
        return  # the page already navigated away, so the click landed
    if not arrived:
        tab.eval("window.__hqTarget && window.__hqTarget.click()")


# ─── tool functions ──────────────────────────────────────────────────────────

def browser_open(url):
    if "://" not in url:
        url = "https://" + url
    tab = _tab_or_open()
    tab.send("Page.navigate", url=url)
    _wait_loaded(tab)
    return _page_report(tab)


def browser_read(find=None):
    tab = _tab_or_open()
    if find:
        text = tab.eval("document.body ? document.body.innerText : ''") or ""
        hits = [l.strip() for l in text.splitlines() if find.lower() in l.lower()]
        return "\n".join(hits[:40]) or f"[no line containing {find!r}]"
    return _page_report(tab)


def browser_click(target):
    tab = _tab_or_open()
    x, y = _find(tab, target)
    _click_at(tab, x, y)
    time.sleep(1.5)
    _wait_loaded(tab, timeout=10)
    return _page_report(tab)


def browser_type(target, text, submit=False):
    tab = _tab_or_open()
    x, y = _find(tab, target)
    _click_at(tab, x, y)
    # A click into a background window does not always move keyboard focus,
    # so focus the field directly too, then clear it and type like a person.
    tab.eval("(() => { const e = window.__hqTarget; if (e) e.focus();"
             " const a = document.activeElement; if (a && 'value' in a) "
             "{ a.value = ''; a.dispatchEvent(new Event('input', {bubbles:true})); } })()")
    tab.send("Input.insertText", text=text)
    if submit:
        before = tab.eval("location.href")
        tab.send("Input.dispatchKeyEvent", type="rawKeyDown", key="Enter", code="Enter",
                 windowsVirtualKeyCode=13, nativeVirtualKeyCode=13)
        tab.send("Input.dispatchKeyEvent", type="char", key="Enter", text="\r")
        tab.send("Input.dispatchKeyEvent", type="keyUp", key="Enter", code="Enter",
                 windowsVirtualKeyCode=13, nativeVirtualKeyCode=13)
        time.sleep(1.2)
        # Background windows sometimes swallow the key. If nothing happened and
        # the field sits in a form, submit the form the way Enter would have.
        if tab.eval("location.href") == before:
            tab.eval("(() => { const f = window.__hqTarget && window.__hqTarget.form;"
                     " if (f) { f.requestSubmit ? f.requestSubmit() : f.submit(); } })()")
            time.sleep(1.2)
        _wait_loaded(tab, timeout=8)
        return _page_report(tab)
    return f"typed into {target}. Use BrowserClick on the submit button, or call again with submit=true."


def browser_screenshot():
    tab = _tab_or_open()
    data = tab.send("Page.captureScreenshot", format="png").get("data", "")
    fd, path = tempfile.mkstemp(prefix="browser-", suffix=".png")
    with os.fdopen(fd, "wb") as f:
        f.write(base64.b64decode(data))
    return f"saved screenshot to {path}"


def browser_show(url):
    """Put a page in front of Matt (queued, closes the stale copy first)."""
    import broker_client
    try:
        broker_client.show(url, owner=OWNER, purpose="shown by local model", wait=30)
        return f"shown to Matt in Brave: {url}"
    except RuntimeError as e:
        return f"screen busy, did not force it ({e}). Tell Matt the link instead: {url}"


# ─── HQ business tools ───────────────────────────────────────────────────────
#
# Same doors Matt's main HQ session uses: the HQ dashboard API for email and
# orders, hq-log for the ledger, the memory folder for rules and lessons.
# Keys are read from the business .env inside this process and never printed.

import re as _re
import subprocess as _sp
import urllib.parse as _up

BIZ = os.path.expanduser("~/OneDrive/Desktop/ineedhemp website" if WIN else "~/Desktop/PROJECTS/ineedhemp website")
# the PC keeps its keys out of OneDrive, in %APPDATA%\ineedhemp\secrets
ENV_FILE = (os.path.join(APPDATA, "ineedhemp", "secrets", "ineedhemp-website.env") if WIN
            else os.path.join(BIZ, ".env"))
# the memory folder is named after the home folder, so it differs per Mac
MEMORY_DIR = os.path.expanduser("~/.claude/projects/C--Users-matt-OneDrive-Desktop-ineedhemp-website/memory") if WIN else \
    os.path.expanduser("~/.claude/projects/" + os.path.expanduser("~").replace("/", "-")
                                + "-Desktop-PROJECTS-ineedhemp-website/memory")
LAST_USER = ""        # agent.py: Matt's latest message
LAST_ANSWER = ""      # agent.py: what the model showed Matt on the turn before


def _env():
    vals = {}
    try:
        for line in open(ENV_FILE, encoding="utf-8-sig"):
            m = _re.match(r"\s*([A-Z0-9_]+)\s*=\s*(.*)\s*$", line)
            if m:
                vals[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    except OSError:
        pass
    return vals


def _hq(path, payload=None, timeout=30):
    import requests
    e = _env()
    url, tok = e.get("HQ_URL", "").rstrip("/"), e.get("HQ_TOKEN", "")
    if not url or not tok:
        return {"error": "HQ_URL / HQ_TOKEN missing from the business .env"}
    h = {"Authorization": f"Bearer {tok}"}
    r = (requests.post(url + path, json=payload, headers=h, timeout=timeout) if payload is not None
         else requests.get(url + path, headers=h, timeout=timeout))
    try:
        return r.json()
    except ValueError:
        return {"error": f"HTTP {r.status_code}: {r.text[:300]}"}


def _say(number):
    """How Matt hears an order number: the last four digits one at a time (2026-10-16, Grok kept
    writing "6398", which the voice reads as six thousand three hundred ninety-eight)."""
    d = "".join(ch for ch in str(number or "") if ch.isdigit())
    return "say: the order ending in " + " ".join(d[-4:]) if d else ""


def _strip_html(t):
    import html
    return html.unescape(_re.sub(r"<[^>]+>", "", t or ""))


REPLY_RULES = """RULES FOR ANY REPLY DRAFT (Matt's, non-negotiable):
- Open with "Hey Martin," (their first name), end with "Thanks / Matt". Short and casual, but normal
  capitalization: every sentence starts with a capital. All-lowercase is retired (since 2026-09-20).
- FIRST reply to a warranty or problem email is ALWAYS diagnostic: ask questions about what
  happened and how they use it. NEVER offer a replacement, refund or free extras in it.
  Close with "let me know and we'll go from there".
- Never imply it's the customer's fault, never imply the part is cheap or weak. Parts are
  precision pieces with a learning curve.
- No numbered lists. No "hope this helps", no corporate language.
- Show Matt the draft and stop. Never send without his go."""


def inbox(account="all"):
    d = _hq(f"/api/email/briefing?account={_up.quote(account)}")
    if "error" in d:
        return "ERROR: " + d["error"]
    lines = []
    for group in ("reply", "review", "glance", "mark_read", "delete"):
        for m in d.get("groups", {}).get(group, []):
            lines.append(f"[{group}] id={m.get('id')} from={m.get('from')} "
                         f"subject={m.get('subject', '')!r}\n    {_strip_html(m.get('snippet', ''))[:220]}")
    if not lines:
        return "inbox is empty"
    # Small models skip "read the rules first", so the rules ride along with
    # the inbox itself (2026-10-16: Gemma's first draft promised a replacement).
    return "\n".join(lines) + "\n\n" + REPLY_RULES


def email_send(reply_to, body):
    """Reply in an existing thread. Only after Matt has said go on THIS draft."""
    ok = _re.search(r"\b(send( it)?|go|yes|yep|ok|okay|approved|looks good|do it)\b", LAST_USER, _re.I)
    no = _re.search(r"\b(don'?t|do not|no|wait|hold|not yet|change)\b", LAST_USER, _re.I)
    if not ok or no:
        return ("NOT SENT. Show Matt the full draft first and wait for him to say send. "
                "His last message did not approve sending.")
    # the exact words must be the ones he saw: a "go" on one draft is not a go
    # on a rewritten one
    squash = lambda t: _re.sub(r"\W+", " ", t).lower().strip()
    if squash(body)[:80] not in squash(LAST_ANSWER):
        return ("NOT SENT. This body is not the draft Matt just approved. Show him this exact "
                "text and wait for send.")
    d = _hq("/api/email/send", {"reply_to": reply_to, "body": body})
    return json.dumps(d)[:600]


def _woo(path, params=None):
    import requests
    e = _env()
    r = requests.get("https://ineedhemp.com/wp-json/wc/v3/" + path, params=params or {},
                     auth=(e.get("WOOCOMMERCE_KEY", ""), e.get("WOOCOMMERCE_SECRET", "")), timeout=40)
    return r.json()


# Plain customs names (2026-10-16). Built from the 47 products on recent
# international orders. A model guessing at "Vortex EZ Carb" called glass caps a
# glass tube; with a fixed name per line there is nothing left to guess.
_CUSTOMS_DEVICE = r"\b(e-?rig|enail|deluxe|fogger|ruby twist|diffuser kit|quest lightning)\b"
_CUSTOMS_ACCESSORY = r"accessor|spare part|replacement|\bfor (the|your|any)\b|adapter|stash"
_CUSTOMS_PARTS = [
    (r"stash cap", "aluminum storage cap"),
    (r"\b(power supply|istick|pico plus)\b", "battery power supply (contains a lithium battery)"),
    (r"heater cups?|ceramic cup|heated ceramic|cup sets?", "ceramic heating cups"),
    (r"crucible|sic\)? insert", "silicon carbide ceramic cup insert"),
    (r"balls|pearls", "silicon carbide ceramic beads"),
    (r"divine crossing|crossing tug|rebuildable[^,&]*heater|concentrate heater|dry herb heater|heater coil|\bcoil\b|\bheater\b", "electric heating element"),
    (r"spacers?", "ceramic spacer"),
    (r"banger", "quartz glass tube"),
    (r"carb cap|ez carb|\bcarb\b", "glass cap"),
    (r"\bslides?\b", "glass slide"),
    (r"vortex top|glass tops?|recycler top|flat top|round top", "glass top"),
    (r"steel tops?", "steel top"),
    (r"glass[^,&]*adapter", "glass adapter"),
    (r"adapter", "metal threaded adapter"),
    (r"hydratube|hydtratube|hubble bubble", "glass water tube"),
    (r"\bstands?\b", "stand"),
    (r"extension cable|\bcable\b", "electrical extension cable"),
    (r"o-?rings?", "rubber o-rings"),
    (r"screws?", "steel screws and hex tool"),
    (r"510 pin|\bpin\b", "metal contact pin"),
    (r"\bjars?\b", "glass jars"),
    (r"boxers|shorts|hoodie|shirt|pullover", "clothing (hemp fabric)"),
]


def _customs_parts(text):
    out = []
    for pat, plain in _CUSTOMS_PARTS:
        if _re.search(pat, text) and plain not in out:
            out.append(plain)
            if plain == "aluminum storage cap":
                break          # "Pico Plus Stash Cap" is a cap, not a battery
    return out


def customs_name(product):
    """Plain customs wording for one line item, or None when nothing on file fits.
    "for the XL Core eRig" says what a part fits, not what it is, so it is cut;
    the option after " - " is what was actually bought."""
    n = product.lower()
    segs = [_re.sub(r"\bfor\b[^&]*", " ", x) for x in n.split(" - ")]
    head, tails = segs[0], segs[1:]
    if _re.search(_CUSTOMS_DEVICE, n) and not _re.search(_CUSTOMS_ACCESSORY, n):
        name = "electric plant extract micro heater (complete unit)"
    else:
        parts = []
        spare = _re.search(r"accessor|spare part", n)
        for seg in (tails if spare and tails else [head] + tails):
            for x in _customs_parts(seg):
                if x not in parts:
                    parts.append(x)
        if not parts:
            parts = _customs_parts(n)
        if "ceramic heating cups" in parts and "electric heating element" in parts:
            parts.remove("electric heating element")
        if "glass adapter" in parts and "metal threaded adapter" in parts:
            parts.remove("metal threaded adapter")
        if not parts:
            return None
        name = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    m = _re.search(r"(\d+)\s*pk|qty\s*(\d+)", n)
    if m and "complete unit" not in name:
        name += f" ({m.group(1) or m.group(2)} pieces)"
    return name


def _order_detail(o):
    sh, bi = o.get("shipping") or {}, o.get("billing") or {}
    lines = [f"#{o['number']} [{_say(o['number'])}] {o['status']} total ${o['total']} ({o.get('currency')}) created {o['date_created'][:10]}",
             f"customer {bi.get('first_name')} {bi.get('last_name')} <{bi.get('email')}> phone {bi.get('phone')}",
             f"ship to {sh.get('first_name')} {sh.get('last_name')}, {sh.get('city')}, {sh.get('state')} "
             f"{sh.get('postcode')} {sh.get('country')}"]
    intl = bool(sh.get("country")) and sh.get("country") != "US"
    for li in o.get("line_items", []):
        lines.append(f"  item: {li['quantity']}x {li['name']} = ${li['total']}")
        if intl:
            cn = customs_name(li["name"])
            lines.append(f"    customs name: {cn}, replacement part for a plant extract micro heater" if cn and "complete unit" not in cn
                         else f"    customs name: {cn}" if cn
                         else "    customs name: NONE ON FILE. Describe it in plain generic words and tell Matt you guessed this one.")
    for sl in o.get("shipping_lines", []):
        lines.append(f"  shipping: {sl.get('method_title')} ${sl.get('total')}")
    if o.get("customer_note"):
        lines.append(f"  customer note: {o['customer_note']}")
    if sh.get("country") and sh.get("country") != "US":
        lines.append("  CUSTOMS RULE: declare exactly what was paid per line plus shipping on its own line. "
                     "Never lower it, never call it a gift or sample. On the invoice, use each line's "
                     "customs name above word for word, never the store's product name.")
    for m in o.get("meta_data", []):
        if "track" in str(m.get("key", "")).lower() and m.get("value"):
            lines.append(f"  {m['key']}: {str(m['value'])[:120]}")
    return "\n".join(lines)


def orders(status="processing", search=""):
    search = str(search or "").strip().lstrip("#")
    if search:
        # HQ's /api/orders ignores search, so look it up in the store itself (2026-10-16 test:
        # a model searched "6316" eight times and only ever got unrelated orders)
        st = status if status and status != "processing" else "any"
        found = []
        try:
            if search.isdigit() and len(search) >= 5:
                found = _woo("orders", {"include": search, "status": "any", "per_page": 1})
            elif search.isdigit():
                # "order ending in 6316": newest orders whose number ends in these digits
                for page in (1, 2, 3):
                    batch = _woo("orders", {"status": "any", "per_page": 100, "page": page})
                    found += [o for o in batch if str(o.get("number", "")).endswith(search)]
                    if found or len(batch) < 100:
                        break
            else:
                found = _woo("orders", {"search": search, "status": st, "per_page": 15})
        except Exception as e:
            return f"ERROR: store lookup failed ({type(e).__name__}: {e})"
        if isinstance(found, dict):
            return "ERROR: " + str(found.get("message", found))[:300]
        if not found:
            return f"no orders matching {search!r} (searched the store directly, any status)"
        if len(found) <= 2:
            return "\n\n".join(_order_detail(o) for o in found)
        return "\n".join(f"#{o['number']} {o['status']} ${o['total']} {o['billing'].get('first_name')} "
                         f"{o['billing'].get('last_name')} <{o['billing'].get('email')}> {o['date_created'][:10]}"
                         for o in found) + "\n(search one order number for its full detail)"
    q = {"status": status} if status else {}
    d = _hq("/api/orders?" + _up.urlencode(q))
    if "error" in d:
        return "ERROR: " + d["error"]
    out = []
    for o in d.get("orders", [])[:40]:
        items = ", ".join(f"{i.get('qty')}x {i.get('name')}" for i in o.get("items", []))
        out.append(f"#{o.get('number')} [{_say(o.get('number'))}] {o.get('status')} ${o.get('total')} {o.get('customer')} "
                   f"<{o.get('email')}> {o.get('date', '')[:10]} | {items}"
                   + (f" | tracking {o['tracking']}" if o.get("tracking") else ""))
    if not out:
        return f"no orders with status={status!r}"
    return f"TOTAL: {len(out)} {status or 'matching'} orders.\n" + "\n".join(out)


def email_thread(id, account="divinetribe"):
    """The whole thread containing message id, oldest first, each message's own words."""
    d = _hq("/api/email/thread?" + _up.urlencode({"id": id, "account": account}), timeout=40)
    if "error" in d:
        return "ERROR: " + str(d["error"])
    import html as _html
    def plain(t):
        if "<html" in t[:500].lower() or "<!doctype" in t[:200].lower():
            t = _re.sub(r"(?is)<(style|script|head)[^>]*>.*?</\1>", " ", t)
            t = _html.unescape(_re.sub(r"(?s)<[^>]*(>|$)", " ", t))
        return _re.sub(r"[ \t]*\n\s*\n+", "\n", _re.sub(r"[ \t]{2,}", " ", t)).strip()[:3000]
    out = []
    for m in d.get("messages", []):
        out.append(f"--- {m.get('date')} | from {m.get('from')} | {m.get('subject')}\n{plain(m.get('body', ''))}")
    return ("\n".join(out) or "empty thread")[-12000:]


def email_search(query, account="divinetribe"):
    """Search ALL mail, read or unread, with a Gmail query (from:, subject:, newer_than:2d...)."""
    d = _hq("/api/gmail/search?" + _up.urlencode({"q": query, "account": account, "max": 10, "full": 1}), timeout=60)
    if "error" in d:
        return "ERROR: " + str(d["error"])
    out = [f"id={m['id']} from={m.get('from')} subject={m.get('subject')!r}\n  {m.get('body', m.get('snippet', ''))[:1200]}"
           for m in d.get("messages", [])]
    return ("\n".join(out) or f"no mail matching {query!r}")[-12000:]


def ledger(term=""):
    if not term:
        return "Give Ledger a term to search: a name, order number, phone or topic."
    # the hqlog module lives in ~/Scripts/hq-ledger on every Mac; the hq-log
    # command wrapper only on some
    sys.path.insert(0, os.path.expanduser("~/Scripts/hq-ledger"))
    try:
        import hqlog
        rows = hqlog.search(term, since="90d", limit=25, timeout=15)
    except Exception as e:
        # no hqlog module here (the PC): ask HQ directly, the same endpoint hqlog uses
        d = _hq("/api/actions?" + _up.urlencode({"q": term, "since": "90d", "limit": 25}))
        if "error" in d and not d.get("actions"):
            return f"ERROR: ledger unreachable ({e}; {d['error']})"
        rows = d.get("actions", [])
    out = []
    for r in rows:
        out.append(" ".join(str(r.get(k, "")) for k in ("when", "kind", "status", "name", "summary")
                            if r.get(k))[:300])
    return "\n".join(out) or f"nothing in the ledger for {term!r} in the last 90 days"


def memory_search(query):
    hits = []
    words = [w.lower() for w in query.split() if len(w) > 2]
    for root, _, files in os.walk(MEMORY_DIR):
        for f in files:
            if not f.endswith(".md"):
                continue
            p = os.path.join(root, f)
            try:
                text = open(p).read()
            except OSError:
                continue
            low = text.lower()
            score = sum(low.count(w) for w in words)
            if score:
                desc = _re.search(r"description:\s*(.*)", text)
                hits.append((score, os.path.relpath(p, MEMORY_DIR), desc.group(1)[:160] if desc else ""))
    hits.sort(reverse=True)
    return "\n".join(f"{n} — {d}" for _, n, d in hits[:15]) or f"no memory mentions {query!r}"


def memory_read(name=""):
    if not name:
        return "Give MemoryRead a file name from MemorySearch, e.g. topics/shipping.md"
    p = os.path.join(MEMORY_DIR, name if name.endswith(".md") else name + ".md")
    if not os.path.abspath(p).startswith(MEMORY_DIR):
        return "ERROR: memory names only"
    try:
        return open(p).read()[:12000]
    except OSError:
        return f"ERROR: no memory file {name!r}. Use MemorySearch first."


def memory_save(name, description, text):
    slug = _re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_")[:60]
    p = os.path.join(MEMORY_DIR, f"local_{slug}.md")
    with open(p, "w") as f:
        f.write(f"---\nname: local_{slug}\ndescription: {description}\nmetadata:\n  type: project\n"
                f"  saved_by: {os.environ.get('AGENT_TITLE', 'local model')}\n---\n\n{text}\n")
    with open(os.path.join(MEMORY_DIR, "topics", "infra-machines.md"), "a") as f:
        f.write(f"- [{description[:60]}](../local_{slug}.md) — saved by a local model\n")
    return f"saved local_{slug}.md"


def web_search(query):
    import requests
    r = requests.post("https://html.duckduckgo.com/html/", data={"q": query},
                      headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    out = []
    for m in _re.finditer(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?'
                          r'class="result__snippet"[^>]*>(.*?)</a>', r.text, _re.S):
        url = m.group(1)
        if "uddg=" in url:
            url = _up.unquote(url.split("uddg=")[1].split("&")[0])
        out.append(f"{_strip_html(m.group(2))}\n  {url}\n  {_strip_html(m.group(3))[:240]}")
        if len(out) >= 8:
            break
    if not out:
        # DuckDuckGo answers some machines with a bot check (202, the PC on 2026-10-16). Search
        # through the real logged-in Brave tab instead, which it treats as a person.
        try:
            tab = _tab_or_open()
            tab.send("Page.navigate", url="https://html.duckduckgo.com/html/?q=" + _up.quote(query))
            _wait_loaded(tab)
            rows = tab.eval("""[...document.querySelectorAll('.result')].slice(0,8).map(r => {
                const a = r.querySelector('.result__a'); const sn = r.querySelector('.result__snippet');
                return a ? [a.innerText, a.href, sn ? sn.innerText : ''] : null }).filter(Boolean)""") or []
            for title, url, snip in rows:
                if "uddg=" in url:
                    url = _up.unquote(url.split("uddg=")[1].split("&")[0])
                out.append(f"{title}\n  {url}\n  {snip[:240]}")
        except Exception as e:
            return f"no results (quick search blocked, browser search failed: {e})"
    return "\n".join(out) or "no results"


def web_fetch(url):
    import requests
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=25)
    t = _re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", r.text)
    t = _re.sub(r"\s*\n\s*", "\n", _strip_html(t))
    t = _re.sub(r"[ \t]{2,}", " ", t).strip()
    return t[:PAGE_TEXT_LIMIT * 2] or f"[HTTP {r.status_code}, no text]"


# ─── more hands: shipping, helpers, jobs, machines, voice, skills ───────────

def _approved(*must_appear):
    """Matt's latest message says go, and every given string was in what he was just shown."""
    ok = _re.search(r"\b(send( it)?|go|yes|yep|ok|okay|approved|do it|buy it|print it|ship it)\b", LAST_USER, _re.I)
    no = _re.search(r"\b(don'?t|do not|no|wait|hold|not yet|change)\b", LAST_USER, _re.I)
    shown = LAST_ANSWER.lower()
    return bool(ok) and not no and all(str(m).lower() in shown for m in must_appear if m)


def shipping_queue():
    q = _hq("/api/shipping/orders")
    if "error" in q:
        return "ERROR: " + q["error"]
    out = []
    for o in q.get("orders", [])[:40]:
        a = o.get("address", {})
        items = ", ".join(f"{i.get('qty', 1)}x {i.get('name', '')[:50]}" for i in o.get("items", []))
        out.append(f"{o.get('store')} #{o.get('id')} [{_say(o.get('id'))}] {o.get('customer')} — {a.get('city')}, {a.get('state')} "
                   f"{a.get('country')} — {o.get('weight_oz')} oz — {items}"
                   + (f" — NOTE: {o['customer_note']}" if o.get("customer_note") else ""))
    if not out:
        return "nothing waiting to ship"
    # small models miscount long lists (Qwen said "nine" while listing eleven of fourteen), so say the totals
    noted = sum(1 for l in out if " — NOTE: " in l)
    return (f"TOTAL: {len(out)} orders waiting to ship, {noted} with a customer note.\n" + "\n".join(out))


def shipping_rates(order_id, weight_oz=None):
    q = _hq("/api/shipping/orders")
    o = next((x for x in q.get("orders", []) if str(x.get("id")) == str(order_id).lstrip("#")), None)
    if not o:
        return f"order {order_id} is not in the shipping queue"
    r = _hq("/api/shipping/rates", {"weight_oz": float(weight_oz or o.get("weight_oz") or 8),
                                    "to_address": o["address"]}, timeout=90)
    if "error" in r:
        return "ERROR: " + str(r["error"])
    rows = sorted(r.get("rates", []), key=lambda x: x.get("rate", 999))[:8]
    return (f"Rates for {o.get('store')} #{o.get('id')} to {o['address'].get('name')}, "
            f"{o['address'].get('city')} {o['address'].get('state')}:\n"
            + "\n".join(f"${x['rate']:.2f} {x['carrier']} {x['service']} ~{x.get('days')}d  "
                        f"(shipment_id={x['shipment_id']} rate_id={x['id']})" for x in rows)
            + "\nRules: show Matt the label preview (ship-to, weight, service, price) and get his go before BuyLabel.")


def buy_label(store, order_id, shipment_id, rate_id, carrier, price):
    """Spends money. Only after Matt saw this order and this price and said go."""
    if not _approved(str(order_id).lstrip("#")[-4:], f"{float(price):.2f}"):
        return ("NOT BOUGHT. Show Matt the label preview first (ship-to, weight, service and the price "
                f"${float(price):.2f}) and wait for him to say go.")
    r = _hq("/api/shipping/ship", {"store": store, "order_id": int(str(order_id).lstrip("#")),
                                   "shipment_id": shipment_id, "rate_id": rate_id, "carrier": carrier},
            timeout=120)
    return json.dumps(r)[:800]


def _agent_cmd():
    return [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent.py")]


def _helper_env():
    """A helper runs on a cloud model so it never needs a second big model in memory."""
    e = _env()
    keys = {**e, **{k: v for k, v in (_re.match(r"\s*(?:export\s+)?([A-Z0-9_]+)\s*=\s*(.*)", l).groups()
                                      for l in open(os.path.expanduser("~/.config/free-api/keys.env"))
                                      if _re.match(r"\s*(?:export\s+)?([A-Z0-9_]+)\s*=", l))}} \
        if os.path.exists(os.path.expanduser("~/.config/free-api/keys.env")) else e
    env = dict(os.environ, AGENT_LEASE_GB="0", PYTHONUNBUFFERED="1", PYTHONUTF8="1")
    env.pop("CLAUDE_SESSION_LABEL", None)
    # Free models only (Matt 10/21 11:32 PM: "get rid of grok completely"; paid Grok/xAI is never used here).
    # The model is the first ":free" one in the hand-judged ranking, the same file keepgoing uses.
    key = keys.get("OPENROUTER_API_KEY", "").strip('"\'')
    if not key:
        return None
    try:
        j = json.load(open(os.path.expanduser("~/.config/free-api/judged.json")))
    except Exception:
        j = {}
    blocked = set(j.get("blocked") or [])
    order = [m for m in (j.get("order") or []) if m.endswith(":free") and m not in blocked]
    model = (order or ["nvidia/nemotron-3-super-120b-a12b:free"])[0]
    env.update(AGENT_TITLE="Helper", AGENT_MODEL=model, AGENT_BACKEND="http",
               AGENT_BASE_URL="https://openrouter.ai/api", AGENT_AUTH_TOKEN=key)
    return env


def helper(task):
    """Hand a self-contained job to a second agent with the same toolbox; returns its answer."""
    env = _helper_env()
    if not env:
        return "helper skipped: no free model key on this machine (paid models are never used for helpers)."
    r = _sp.run(_agent_cmd() + ["-p", task], env=env, capture_output=True, text=True, timeout=900)
    out = (r.stdout or "").strip()
    return out[-8000:] or f"helper returned nothing. {r.stderr[-500:]}"


JOBS_DIR = os.path.expanduser("~/.cache/agent-jobs")


def background_job(command, label=""):
    os.makedirs(JOBS_DIR, exist_ok=True)
    jid = time.strftime("%H%M%S") + "-" + _re.sub(r"\W+", "-", label or command)[:24].strip("-")
    log = os.path.join(JOBS_DIR, jid + ".log")
    p = _sp.Popen(f"({command}); echo \"[exit $?]\"", shell=True, stdout=open(log, "w"),
                  stderr=_sp.STDOUT, stdin=_sp.DEVNULL, start_new_session=True)
    open(os.path.join(JOBS_DIR, jid + ".pid"), "w").write(str(p.pid))
    return f"started job {jid} (pid {p.pid}). Check it with JobStatus {jid}."


def job_status(job_id=""):
    if not job_id:
        jobs = sorted(f[:-4] for f in os.listdir(JOBS_DIR) if f.endswith(".log")) if os.path.isdir(JOBS_DIR) else []
        return "\n".join(jobs[-15:]) or "no jobs"
    log = os.path.join(JOBS_DIR, job_id + ".log")
    try:
        text = open(log, errors="replace").read()
    except OSError:
        return f"no job {job_id}"
    done = "[exit " in text[-40:]
    return ("DONE" if done else "RUNNING") + "\n" + text[-4000:]


def schedule(minutes, task):
    """Run a task for a helper agent later; Matt gets a notification with the answer."""
    minutes = max(1, int(float(minutes)))
    os.makedirs(JOBS_DIR, exist_ok=True)
    jid = time.strftime("%H%M%S") + "-sched"
    script = os.path.join(JOBS_DIR, jid + ".py")
    open(script, "w").write(
        "import time, subprocess, os, sys, json\n"
        f"time.sleep({minutes * 60})\n"
        f"sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})\n"
        "import hq_tools as h\n"
        f"ans = h.helper({task!r})\n"
        f"open({os.path.join(JOBS_DIR, jid + '.log')!r}, 'w').write(ans + '\\n[exit 0]')\n"
        "h.notify_matt(ans[:220], title='Scheduled job done')\n")
    _sp.Popen([sys.executable, script], stdout=_sp.DEVNULL, stderr=_sp.DEVNULL, stdin=_sp.DEVNULL,
              start_new_session=True)
    return f"scheduled {jid} to run in {minutes} min; the answer lands in JobStatus {jid} and a notification."


def notify_matt(message, title="HQ"):
    """A Mac notification on his screen. Never a text from here: he is at this keyboard."""
    msg = message.replace('"', "'")[:240]
    _sp.run(["osascript", "-e", f'display notification "{msg}" with title "{title}"'], timeout=10)
    return "notified"


def speak(text):
    """Say it out loud on this Mac through his narrator voice."""
    sp = os.path.expanduser("~/.local/bin/speak")
    if not os.path.exists(sp):
        return "ERROR: no speak command on this Mac"
    _sp.Popen([sp, text[:1200]], stdout=_sp.DEVNULL, stderr=_sp.DEVNULL, start_new_session=True)
    return "speaking"


def skill(name=""):
    """His saved playbooks. No name: list them. With a name: the full instructions to follow."""
    roots = [os.path.expanduser("~/.claude/skills")]
    found = {}
    for r in roots:
        for d in sorted(os.listdir(r)) if os.path.isdir(r) else []:
            f = os.path.join(r, d, "SKILL.md")
            if os.path.exists(f):
                found[d] = f
    if not name:
        lines = []
        for d, f in found.items():
            desc = _re.search(r"description:\s*(.*)", open(f).read())
            lines.append(f"{d} — {(desc.group(1) if desc else '')[:150]}")
        return "\n".join(lines) or "no skills"
    f = found.get(name)
    return open(f).read()[:12000] if f else f"no skill {name!r}. Call Skill with no name to list them."


def mini_run(command):
    mini = os.path.expanduser("~/.local/bin/mini")
    # on the mini itself there is no `mini` wrapper: just run it here
    argv = [mini, "-t", "60", command] if os.path.exists(mini) else ["/bin/bash", "-lc", command]
    r = _sp.run(argv, capture_output=True, text=True, timeout=90)
    return ((r.stdout or "") + (r.stderr or "")).strip()[-8000:] or "[no output]"


def pc_run(powershell):
    r = _sp.run([os.path.expanduser("~/Scripts/pc-run"), powershell], capture_output=True, text=True, timeout=120)
    return ((r.stdout or "") + (r.stderr or "")).strip()[-8000:] or "[no output]"


def print_label(label_url):
    """Prints on the shop's thermal printer. Only after Matt said print."""
    if not _approved():
        return "NOT PRINTED. Labels cost money; print only after Matt says print."
    r = _sp.run([os.path.expanduser("~/Scripts/pc-print"), label_url], capture_output=True, text=True, timeout=120)
    return ((r.stdout or "") + (r.stderr or "")).strip()[-2000:]


def screenshot():
    """A silent picture of this Mac's screen; returns the file path."""
    path = os.path.join(tempfile.gettempdir(), time.strftime("screen-%H%M%S.png"))
    _sp.run(["screencapture", "-x", path], timeout=15)
    return f"saved screen to {path}" if os.path.exists(path) else "ERROR: screenshot failed"


# ─── other machines + texts (2026-10-16 midday) ─────────────────────────────

def _this_mac():
    try:
        n = _sp.run(["scutil", "--get", "ComputerName"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        n = ""
    return "mini" if "mini" in n.lower() else "m5"


def _on_mini(command, timeout=60):
    """Run a shell command on the mini: here if this IS the mini, else through the HQ job queue."""
    if _this_mac() == "mini":
        argv = ["/bin/bash", "-lc", command]
    else:
        argv = [os.path.expanduser("~/.local/bin/mini"), "-t", str(timeout), command]
    r = _sp.run(argv, capture_output=True, text=True, timeout=timeout + 30)
    return ((r.stdout or "") + (r.stderr or "")).strip()


def vps_run(command):
    """Shell on the VPS (1 CPU, 3.8 GB, so keep heavy work off it)."""
    r = _sp.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "vps", command],
                capture_output=True, text=True, timeout=120)
    return ((r.stdout or "") + (r.stderr or "")).strip()[-8000:] or "[no output]"


def m5_run(command):
    """Shell on Matt's M5 laptop: here if this is the M5, else through FiaOS in Brave."""
    if _this_mac() == "m5":
        r = _sp.run(["/bin/bash", "-lc", command], capture_output=True, text=True, timeout=120)
        return ((r.stdout or "") + (r.stderr or "")).strip()[-8000:] or "[no output]"
    try:
        sys.path.insert(0, os.path.expanduser("~/Scripts"))
        import fia_m5
        out = fia_m5.run(command, "m5") or ""
    except Exception as e:
        return f"ERROR: could not reach the M5 ({type(e).__name__}: {e})"
    return str(out)[-8000:] or "[no output]"


def _digits(phone):
    d = _re.sub(r"\D", "", str(phone or ""))
    return d[-10:]


def texts_read(phone="", limit=20):
    """Recent texts from the mini's Messages (where customer texts land)."""
    limit = max(1, min(int(limit or 20), 60))
    where = ""
    if phone:
        d = _digits(phone)
        if not d and "@" not in str(phone):
            return "ERROR: give a phone number or an email handle"
        where = f"AND h.id LIKE '%{d}'" if d else "AND h.id = '" + str(phone).replace("'", "") + "'"
    sql = ("SELECT datetime(m.date/1000000000+978307200,'unixepoch','localtime'), "
           "CASE m.is_from_me WHEN 1 THEN 'me' ELSE 'them' END, h.id, m.service, "
           "replace(coalesce(m.text,''),char(10),' ') FROM message m "
           "LEFT JOIN handle h ON m.handle_id=h.ROWID WHERE coalesce(m.text,'')!='' "
           f"{where} ORDER BY m.date DESC LIMIT {limit};")
    out = _on_mini("sqlite3 -readonly -separator ' | ' ~/Library/Messages/chat.db " + _sh_quote(sql))
    return out[-8000:] or "no texts found"


def _sh_quote(s):
    return "'" + s.replace("'", "'\\''") + "'"


def text_send(phone, body):
    """Text a customer from the mini's Messages. Only the exact draft Matt just approved."""
    if not _approved():
        return ("NOT SENT. Show Matt the exact text first and wait for him to say send. "
                "His last message did not approve sending.")
    squash = lambda t: _re.sub(r"\W+", " ", t).lower().strip()
    if squash(body)[:80] not in squash(LAST_ANSWER):
        return "NOT SENT. This is not the text Matt just approved. Show him this exact text and wait for send."
    # house rule: no greeting by name and no "it's matt" in a text, ever
    if _re.search(r"\b(it'?s|this is) matt\b", body, _re.I) or \
       _re.match(r"\s*(hey|hi|hello)\s+[A-Za-z]+\s*[,!.]", body, _re.I):
        return ("NOT SENT. Texts never open with the person's name and never say \"it's matt\". "
                "Rewrite it without that, show Matt, and wait for send.")
    d = _digits(phone)
    if len(d) != 10:
        return "ERROR: need a 10-digit US phone number"
    out = _on_mini("TEXT_SENDER=engine ~/Scripts/order-notifier/send_imessage.sh "
                   + _sh_quote("+1" + d) + " " + _sh_quote(body), timeout=90)
    # the sender's printed verdict comes from chat.db flags, not the AppleScript exit
    return out[-1500:] or "[no output: check TextsRead before telling Matt it went]"


# ─── Windows versions (the shop PC) ─────────────────────────────────────────
if WIN:
    def _ps(script, timeout=60):
        r = _sp.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                    capture_output=True, text=True, timeout=timeout)
        return ((r.stdout or "") + (r.stderr or "")).strip()

    def notify_matt(message, title="HQ"):
        m = message.replace("'", "`'")[:240]
        _ps("Add-Type -AssemblyName System.Windows.Forms; $n = New-Object System.Windows.Forms.NotifyIcon; "
            "$n.Icon = [System.Drawing.SystemIcons]::Information; $n.Visible = $true; "
            f"$n.ShowBalloonTip(8000, '{title}', '{m}', 'Info'); Start-Sleep 9; $n.Dispose()", timeout=20)
        return "notified"

    def speak(text):
        t = text.replace("'", "`'")[:1200]
        _sp.Popen(["powershell", "-NoProfile", "-Command",
                   f"Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{t}')"],
                  stdout=_sp.DEVNULL, stderr=_sp.DEVNULL)
        return "speaking"

    def screenshot():
        path = os.path.join(tempfile.gettempdir(), time.strftime("screen-%H%M%S.png"))
        _ps("Add-Type -AssemblyName System.Windows.Forms,System.Drawing; "
            "$b = [System.Windows.Forms.SystemInformation]::VirtualScreen; "
            "$i = New-Object System.Drawing.Bitmap $b.Width, $b.Height; $g = [System.Drawing.Graphics]::FromImage($i); "
            f"$g.CopyFromScreen($b.Left, $b.Top, 0, 0, $i.Size); $i.Save('{path}')", timeout=30)
        return f"saved screen to {path}" if os.path.exists(path) else "ERROR: screenshot failed"

    def pc_run(powershell):   # we are the PC
        return _ps(powershell, timeout=120)[-8000:] or "[no output]"

    def print_label(label_url):
        if not _approved():
            return "NOT PRINTED. Labels cost money; print only after Matt says print."
        import requests
        try:
            r = requests.post("http://127.0.0.1:9234/", json={"label_url": label_url}, timeout=60)
            return r.text[:500]
        except Exception as e:
            return f"ERROR: print server on this PC not answering ({e})"

    def mini_run(command):
        """Through the HQ job queue, the same way the `mini` command does it on the Macs."""
        q = _hq("/api/jobs/queue", {"target": "mini", "cmd": command, "label": "pc-agent"})
        jid = (q.get("job") or {}).get("id")
        if not jid:
            return "ERROR: HQ job queue refused: " + json.dumps(q)[:300]
        end = time.time() + 90
        while time.time() < end:
            j = (_hq(f"/api/jobs/get/{jid}") or {}).get("job") or {}
            if j.get("status") in ("done", "error", "completed"):
                return ((j.get("stdout") or "") + (j.get("stderr") or "")).strip()[-8000:] or "[no output]"
            time.sleep(2)
        return f"job {jid} still running on the mini after 90s"


# ─── schemas (terse on purpose — re-sent every turn) ────────────────────────

HQ_TOOLS = [
    {
        "name": "BrowserOpen",
        "description": ("Open a URL in your own tab of Matt's logged-in Brave (hidden "
                        "from him). Returns page text plus numbered clickable elements."),
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string", "description": "Page to open."}},
            "required": ["url"]},
    },
    {
        "name": "BrowserRead",
        "description": "Re-read your tab. With find=, return only lines containing that text.",
        "parameters": {"type": "object", "properties": {
            "find": {"type": "string", "description": "Optional text to search for."}},
            "required": []},
    },
    {
        "name": "BrowserClick",
        "description": "Click an element by its number from the last read, or by its visible text.",
        "parameters": {"type": "object", "properties": {
            "target": {"type": "string", "description": "Element number or visible text."}},
            "required": ["target"]},
    },
    {
        "name": "BrowserType",
        "description": "Type into a field (number or label). submit=true presses Enter.",
        "parameters": {"type": "object", "properties": {
            "target": {"type": "string", "description": "Field number or label."},
            "text": {"type": "string", "description": "What to type."},
            "submit": {"type": "boolean", "description": "Press Enter after."}},
            "required": ["target", "text"]},
    },
    {
        "name": "BrowserScreenshot",
        "description": "Save a PNG of your tab and return its path.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "BrowserShow",
        "description": "Put a page on Matt's screen in Brave so he can see it.",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string", "description": "Page to show him."}},
            "required": ["url"]},
    },
    {
        "name": "Inbox",
        "description": "Matt's unread email across all accounts, triaged, with message ids.",
        "parameters": {"type": "object", "properties": {
            "account": {"type": "string", "description": "all (default), divinetribe, divinetribe1, nicedreamz"}},
            "required": []},
    },
    {
        "name": "EmailSend",
        "description": ("Reply in an existing email thread. ONLY after showing Matt the exact draft "
                        "and he said send. Otherwise it refuses."),
        "parameters": {"type": "object", "properties": {
            "reply_to": {"type": "string", "description": "Message id from Inbox."},
            "body": {"type": "string", "description": "The approved reply text."}},
            "required": ["reply_to", "body"]},
    },
    {
        "name": "Orders",
        "description": ("WooCommerce orders. 'processing' = paid and waiting to ship (default). "
                        "'pending' = unpaid invoices, NOT waiting to ship. Also completed, on-hold, any."),
        "parameters": {"type": "object", "properties": {
            "status": {"type": "string", "description": "Order status filter."},
            "search": {"type": "string", "description": "Name, email, full order number, or the last digits (\"6316\"). One match returns full detail: items, prices, shipping, address."}},
            "required": []},
    },
    {
        "name": "Ledger",
        "description": "Search the HQ ledger of what was actually done (texts, emails, labels, orders).",
        "parameters": {"type": "object", "properties": {
            "term": {"type": "string", "description": "Name, order number, phone, topic."}},
            "required": ["term"]},
    },
    {
        "name": "MemorySearch",
        "description": "Search Matt's trained rules and lessons. Do this before customer, order or website work.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Words to look for."}},
            "required": ["query"]},
    },
    {
        "name": "MemoryRead",
        "description": "Read one memory file by the name MemorySearch returned.",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string", "description": "e.g. topics/shipping.md"}},
            "required": ["name"]},
    },
    {
        "name": "MemorySave",
        "description": "Save a lesson Matt taught you, so every model remembers it next time.",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string", "description": "Short slug."},
            "description": {"type": "string", "description": "One line summary."},
            "text": {"type": "string", "description": "The lesson, with why."}},
            "required": ["name", "description", "text"]},
    },
    {
        "name": "WebSearch",
        "description": "Search the web. Returns titles, links and snippets.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to search for."}},
            "required": ["query"]},
    },
    {
        "name": "WebFetch",
        "description": "Fetch a URL and return its readable text (no browser needed).",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string", "description": "Page to fetch."}},
            "required": ["url"]},
    },
    {"name": "ShippingQueue", "description": "Paid orders waiting to ship, with address, weight and notes.",
     "parameters": {"type": "object", "properties": {}, "required": []}},
    {"name": "ShippingRates", "description": "Live label prices for an order in the shipping queue.",
     "parameters": {"type": "object", "properties": {
         "order_id": {"type": "string", "description": "Order number."},
         "weight_oz": {"type": "number", "description": "Packed weight, if different."}}, "required": ["order_id"]}},
    {"name": "BuyLabel", "description": ("Buy a shipping label. Spends money. ONLY after Matt saw the preview with "
                                         "this order and price and said go."),
     "parameters": {"type": "object", "properties": {
         "store": {"type": "string"}, "order_id": {"type": "string"}, "shipment_id": {"type": "string"},
         "rate_id": {"type": "string"}, "carrier": {"type": "string"}, "price": {"type": "number"}},
         "required": ["store", "order_id", "shipment_id", "rate_id", "carrier", "price"]}},
    {"name": "PrintLabel", "description": "Print a label URL on the shop printer. Only after Matt says print.",
     "parameters": {"type": "object", "properties": {"label_url": {"type": "string"}}, "required": ["label_url"]}},
    {"name": "Helper", "description": ("Give a self-contained job to a second agent with the same tools. "
                                       "Use for side research or a long lookup. Returns its answer."),
     "parameters": {"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]}},
    {"name": "BackgroundJob", "description": "Start a long command in the background and keep talking.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "label": {"type": "string"}},
                    "required": ["command"]}},
    {"name": "JobStatus", "description": "Check a background or scheduled job (no id lists them).",
     "parameters": {"type": "object", "properties": {"job_id": {"type": "string"}}, "required": []}},
    {"name": "Schedule", "description": "Run a task later (minutes from now); Matt gets a notification with the answer.",
     "parameters": {"type": "object", "properties": {"minutes": {"type": "number"}, "task": {"type": "string"}},
                    "required": ["minutes", "task"]}},
    {"name": "NotifyMatt", "description": "Pop a notification on Matt's screen.",
     "parameters": {"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]}},
    {"name": "Speak", "description": "Say something out loud on this Mac in his narrator voice.",
     "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "Skill", "description": "Matt's saved playbooks. No name lists them; a name returns the steps to follow.",
     "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": []}},
    {"name": "MiniRun", "description": "Run a shell command on the Mac mini (always-on box).",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    {"name": "PcRun", "description": "Run PowerShell on the shop PC.",
     "parameters": {"type": "object", "properties": {"powershell": {"type": "string"}}, "required": ["powershell"]}},
    {"name": "Screenshot", "description": "Silent picture of this Mac's screen; returns the path.",
     "parameters": {"type": "object", "properties": {}, "required": []}},
    {"name": "EmailThread", "description": "Read a whole email thread (every message, oldest first) from any message id Inbox or EmailSearch gave you.",
     "parameters": {"type": "object", "properties": {"id": {"type": "string"},
         "account": {"type": "string", "description": "divinetribe (default), divinetribe1, nicedreamz"}}, "required": ["id"]}},
    {"name": "EmailSearch", "description": "Search ALL mail, read or unread, Gmail query style: from:martin newer_than:7d. Returns full bodies.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"},
         "account": {"type": "string", "description": "divinetribe (default), divinetribe1, nicedreamz"}}, "required": ["query"]}},
    {"name": "VpsRun", "description": "Run a shell command on the VPS (HQ, nginx, Song Forge app). Tiny box: no heavy jobs.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    {"name": "M5Run", "description": "Run a shell command on Matt's M5 laptop.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    {"name": "TextsRead", "description": "Recent texts from Messages, newest first. Give a phone to see one thread.",
     "parameters": {"type": "object", "properties": {
         "phone": {"type": "string", "description": "Optional phone number or email handle."},
         "limit": {"type": "integer", "description": "How many (default 20)."}}, "required": []}},
    {"name": "TextSend", "description": ("Text a customer from the mini's Messages. ONLY the exact text Matt was "
                                          "shown and said send to. Never open with their name, never say it's matt."),
     "parameters": {"type": "object", "properties": {
         "phone": {"type": "string"}, "body": {"type": "string", "description": "The approved text."}},
         "required": ["phone", "body"]}},
]

HQ_DISPATCH = {
    "BrowserOpen": browser_open,
    "BrowserRead": browser_read,
    "BrowserClick": browser_click,
    "BrowserType": browser_type,
    "BrowserScreenshot": browser_screenshot,
    "BrowserShow": browser_show,
    "Inbox": inbox,
    "EmailSend": email_send,
    "Orders": orders,
    "Ledger": ledger,
    "MemorySearch": memory_search,
    "MemoryRead": memory_read,
    "MemorySave": memory_save,
    "WebSearch": web_search,
    "WebFetch": web_fetch,
    "ShippingQueue": shipping_queue,
    "ShippingRates": shipping_rates,
    "BuyLabel": buy_label,
    "PrintLabel": print_label,
    "Helper": helper,
    "BackgroundJob": background_job,
    "JobStatus": job_status,
    "Schedule": schedule,
    "NotifyMatt": notify_matt,
    "Speak": speak,
    "Skill": skill,
    "MiniRun": mini_run,
    "PcRun": pc_run,
    "Screenshot": screenshot,
    "EmailThread": email_thread,
    "EmailSearch": email_search,
    "VpsRun": vps_run,
    "M5Run": m5_run,
    "TextsRead": texts_read,
    "TextSend": text_send,
}


# ─── draft check (2026-10-16) ───────────────────────────────────────────────
# Runs on the model's final answer before Matt sees it. Catches the two slips
# the real-task tests found: a wrong invoice total, and product words Matt
# does not want on customs paperwork. Returns a correction for the model, or None.

_CUSTOMS_WORDS = _re.compile(r"\b(bangers?|vaporizers?|vapes?|vaping|dabs?|dabbing|e-?rigs?|carb caps?|carbs?)\b", _re.I)


_CJK_SHARE = 0.6


def draft_check(answer, seen):
    """answer = the model's final text; seen = every tool result from this turn, joined."""
    issues = []
    letters = [c for c in answer if c.isalpha()]
    cjk = sum(1 for c in letters if "\u3040" <= c <= "\u30ff" or "\u3400" <= c <= "\u9fff" or "\uac00" <= c <= "\ud7af")
    if letters and cjk / len(letters) > _CJK_SHARE:
        issues.append("Your answer came out in Chinese/Japanese/Korean. Matt reads English: write the whole "
                      "answer again in plain English (a supplier email may keep its Chinese copy below the English).")
    if "CUSTOMS RULE" in seen:
        words = sorted({w.lower() for w in _CUSTOMS_WORDS.findall(answer)})
        if words:
            issues.append("This is customs paperwork for an international order. Remove these words "
                          f"from the invoice and the email: {', '.join(words)}. Use plain generic names "
                          "(quartz glass tube, glass cap, ceramic heating cup, metal threaded adapter).")
    # every order whose full detail was pulled this turn: total, shipping, goods
    real = {}
    for blk in _re.split(r"\n(?=#\d+ )", seen):
        m = _re.match(r"#(\d+) (?:\[[^\]]*\] )?\S+ total \$([\d,]+\.\d{2})", blk)
        if not m:
            continue
        tot = float(m.group(2).replace(",", ""))
        ship = sum(float(x.replace(",", "")) for x in _re.findall(r"shipping: .*?\$([\d,]+\.\d{2})", blk))
        real[m.group(1)] = (tot, ship, round(tot - ship, 2))
    # 11/15: a NEW invoice is not one of the orders it was looked up from. The check forced Bryn's UPS Economy
    # invoice onto his failed USPS Express order's $290.77. An Invoice preview's own TOTAL is a real figure too.
    previews = {float(x.replace(",", "")) for x in _re.findall(r"(?m)^\s*TOTAL \$([\d,]+\.\d{2})", seen)}
    if real:
        ok = {round(v, 2) for t in real.values() for v in t} | {round(x, 2) for x in previews}
        # the amount a total line lands on is its LAST dollar figure
        # ("$99.16 goods + $21.40 shipping = $120.56" lands on $120.56)
        stated = []
        for ln in answer.splitlines():
            if _re.search(r"(?i)\btotal\b", ln):
                amts = _re.findall(r"\$\s?([\d,]+\.\d{2})", ln)
                if amts:
                    stated.append(float(amts[-1].replace(",", "")))
        bad = [x for x in stated if round(x, 2) not in ok]
        if bad:
            facts = "; ".join(f"order {k}: total ${t:.2f} = goods ${g:.2f} + shipping ${s:.2f}"
                              for k, (t, s, g) in real.items())
            issues.append(f"Check the math. You wrote a total of ${bad[0]:.2f}, but the store says {facts}. "
                          "The order total already includes shipping. Fix every total in the draft.")
    # "$99.16 plus $21.40 shipping": the order total already includes shipping
    for k, (t, sh, g) in real.items():
        if sh and _re.search(rf"\$\s?{t:.2f}[^\n$]{{0,25}}(\+|plus|and)\s*\$\s?{sh:.2f}", answer.replace(",", "")):
            issues.append(f"You added shipping on top of the order total: ${t:.2f} already includes the "
                          f"${sh:.2f} shipping (goods ${g:.2f} + shipping ${sh:.2f} = ${t:.2f}). Fix it everywhere.")
            break
    # guesses about how a carrier or customs will act, stated as fact to a customer
    for sent in _re.split(r"(?<=[.!?])\s+", answer):
        if _re.search(r"(?i)\b(ups|usps|fedex|dhl|customs|zoll|broker|carrier|they|power of attorney|importing|required)\b", sent) and \
           _re.search(r"(?i)\b(usually|typically|most of the time|normally|generally|tends? to|will (waive|accept|release))\b", sent):
            issues.append("You told the customer how UPS/customs usually behaves. You have no source for "
                          f"that (\"{sent.strip()[:120]}\"). Turn it into something they can ask UPS instead.")
            break
    # a file path stated as found must be real (2026-10-16: Gemma skipped FindOnComputer and
    # answered "Found it at .../shipping/labels/Krista_Emory_Label.png", a file that never existed)
    for raw in _re.findall(r"(?:~|/Users|/Volumes|/private|/tmp|/opt|/etc|/var)/[^\n`'\"<>()\[\]]+", answer):
        # folder names have spaces ("ineedhemp website"), so try the full run, then drop words off the end
        words = raw.split(" ")
        cands = [" ".join(words[:i]).rstrip(".,;:!?*") for i in range(len(words), 0, -1)]
        # a real file on disk always passes; the slash minimum only guards the substring match
        # (2026-10-17: "~/bolt-work/Bolt-74B-A9B-MLX-8bit" has two slashes, was flagged, answer printed twice)
        if any(os.path.exists(os.path.expanduser(c)) or (c.count("/") >= 3 and c in seen) for c in cands):
            continue
        p = cands[-1]
        m = _re.match(r"/Users/([^/]+)/", p)
        if m and m.group(1) != os.path.basename(os.path.expanduser("~")):
            continue    # another machine's path (MiniRun / M5Run); it can't be checked from here
        issues.append(f"The file {p} does not exist on this computer and no tool returned it. Never state a "
                      "location you did not get from a tool. Search for it (FindOnComputer), or say you could not find it.")
        break
    if not issues:
        return None
    return ("Before Matt sees this, fix your answer: " + " ".join(issues) +
            " Then give the whole corrected answer again, with no note about the fix.")


# ─── store hands (2026-10-16 night): catalog, invoices, order updates, inbox tidy, checklist ───
# Before this, a model asked to make an invoice had to hand-write curl against Woo
# and guess product ids. Now: Products finds the ids, Invoice previews then creates.

def _woo_write(method, path, body):
    import requests
    e = _env()
    r = requests.request(method, "https://ineedhemp.com/wp-json/wc/v3/" + path, json=body,
                         auth=(e.get("WOOCOMMERCE_KEY", ""), e.get("WOOCOMMERCE_SECRET", "")), timeout=60)
    try:
        return r.json()
    except ValueError:
        return {"message": f"HTTP {r.status_code}: {r.text[:300]}"}


def _attrs(v):
    return ", ".join(f"{a.get('name')}: {a.get('option')}" for a in v.get("attributes", [])) or "default"


def products(search):
    """Catalog lookup, variations included (Tug cups lived on the Tug page, 10/2)."""
    s = str(search or "").strip().lstrip("#")
    try:
        found = (_woo("products", {"include": s, "per_page": 1}) if s.isdigit()
                 else _woo("products", {"search": s, "per_page": 12, "status": "publish"}))
    except Exception as e:
        return f"ERROR: store lookup failed ({type(e).__name__}: {e})"
    if isinstance(found, dict):
        return "ERROR: " + str(found.get("message", found))[:300]
    if not found:
        return (f"no products matching {s!r}. Try one or two plain words (\"tug\", \"cup\", \"slide\"); "
                "the part may be an option on the device's own page.")
    out = []
    for i, p in enumerate(found):
        out.append(f"product_id={p['id']} {p['name']} | ${p.get('price') or '?'} | {p.get('stock_status')} | {p.get('type')}")
        if p.get("type") == "variable" and i < 8:
            # 2026-10-16 sim: the Core was 5th of 12 hits, got no options, and Grok fell back to curl
            vs = _woo(f"products/{p['id']}/variations", {"per_page": 30})
            for v in vs if isinstance(vs, list) else []:
                out.append(f"    variation_id={v['id']} {_attrs(v)} | ${v.get('price') or '?'} | {v.get('stock_status')}")
    return "\n".join(out) + "\nFor an invoice line, a variable product needs its variation_id."


def _last_order_for(email):
    found = _woo("orders", {"search": email, "status": "any", "per_page": 5})
    if not isinstance(found, list):
        return None
    return next((o for o in found if (o.get("billing") or {}).get("email", "").lower() == email.lower()), None)


def invoice(email, items, customer_note="", shipping=0, create=False):
    """Pending WooCommerce invoice. create=false (default) = preview only. create=true only
    after Matt saw the preview with this email and this total and said go."""
    email = str(email or "").strip()
    if isinstance(items, str):
        try:
            items = json.loads(items)
        except ValueError:
            return "ERROR: items must be a list like [{\"product_id\": 177163, \"quantity\": 1}]"
    if not email or not items:
        return "ERROR: need the customer's email and at least one item"
    last = _last_order_for(email)
    lines, rows, total = [], [], 0.0
    for it in items:
        pid, vid = int(it.get("product_id") or 0), int(it.get("variation_id") or 0)
        qty = int(it.get("quantity") or 1)
        p = _woo("products", {"include": pid, "per_page": 1})
        if not isinstance(p, list) or not p:
            return f"ERROR: no product_id {pid}. Use Products to find the right id."
        p = p[0]
        if p.get("type") == "variable" and not vid:
            return f"ERROR: {p['name']} has options. Use Products and pass the variation_id."
        name, price = p["name"], p.get("price")
        if vid:
            v = _woo(f"products/{pid}/variations/{vid}")
            if not isinstance(v, dict) or "id" not in v:
                return f"ERROR: variation {vid} is not on product {pid}"
            name, price = f"{p['name']} - {_attrs(v)}", v.get("price")
        unit = float(it["price"]) if it.get("price") not in (None, "") else float(price or 0)
        total += unit * qty
        lines.append(f"  {qty}x {name} @ ${unit:.2f} = ${unit * qty:.2f}")
        li = {"product_id": pid, "quantity": qty, "subtotal": f"{unit * qty:.2f}", "total": f"{unit * qty:.2f}"}
        if vid:
            li["variation_id"] = vid
        rows.append(li)
    ship = float(shipping or 0)
    total = round(total + ship, 2)
    who = ((last or {}).get("billing") or {})
    head = (f"INVOICE for {who.get('first_name', '')} {who.get('last_name', '')} <{email}>"
            + ("" if last else " (NO PAST ORDER FOUND: no saved address, the customer fills it in at checkout)"))
    preview = "\n".join([head] + lines + ([f"  shipping ${ship:.2f}"] if ship else [])
                        + ([f"  note on invoice: {customer_note}"] if customer_note else [])
                        + [f"  TOTAL ${total:.2f}"])
    if not create or str(create).lower() in ("false", "0", "no"):
        # 11/15: Qwen built a new invoice for Bryn with a made-up $100 shipping while his own pending
        # UPS Economy order sat in the store. The "search Orders first" rule was skipped, so the preview does it.
        open_ = ""
        try:
            mine = [o for o in _woo("orders", {"search": email, "status": "any", "per_page": 20})
                    if isinstance(o, dict) and o.get("status") in ("pending", "on-hold", "failed")
                    and str(o.get("billing", {}).get("email", "")).lower() == str(email).lower()]
            if mine:
                open_ = ("\n\nTHIS CUSTOMER ALREADY HAS UNPAID ORDERS. Tell Matt about them above the preview; one may "
                         "already be the invoice he wants (the customer's own shipping pick and real shipping price):\n" +
                         "\n".join(f"  #{o['number']} [{_say(o['number'])}] {o['status']} total ${o['total']} "
                                   f"shipping {', '.join(l.get('method_title', '') + ' $' + str(l.get('total')) for l in o.get('shipping_lines', []))} "
                                   f"created {o['date_created'][:10]}" for o in mine))
        except Exception:
            pass
        return preview + open_ + "\n\nPREVIEW ONLY, nothing created. Show Matt this exact preview with the total and wait for his go."
    if not _approved(email, f"{total:.2f}"):
        return "NOT CREATED. Show Matt the preview (customer email and TOTAL $%.2f) first and wait for go.\n%s" % (total, preview)
    body = {"status": "pending", "line_items": rows, "customer_note": customer_note or "",
            "meta_data": [{"key": "_no_coupon", "value": "yes"}],
            "billing": dict(who, email=email) if last else {"email": email},
            "shipping": (last or {}).get("shipping") or {}}
    if last and last.get("customer_id"):
        body["customer_id"] = last["customer_id"]
    if ship:
        body["shipping_lines"] = [{"method_id": "flat_rate", "method_title": "Shipping", "total": f"{ship:.2f}"}]
    o = _woo_write("POST", "orders", body)
    if "id" not in o:
        return "ERROR: store refused it: " + str(o.get("message", o))[:300]
    url = f"https://ineedhemp.com/wp-admin/post.php?post={o['id']}&action=edit"
    try:
        shown = browser_show(url)
    except Exception as e:
        shown = f"(could not put it on screen: {e})"
    return (f"CREATED pending invoice #{o['number']} [{_say(o['number'])}] total ${o['total']}. "
            f"Opened for Matt: {url} {shown}\nPay link for the customer: {o.get('payment_url', '')}")


def order_update(order_id, note="", status="", tracking="", carrier=""):
    """Private note any time. A status change emails the customer, so only on Matt's go."""
    oid = str(order_id or "").lstrip("#").strip()
    if not oid.isdigit():
        return "ERROR: need the full order number (use Orders to find it)"
    done = []
    if tracking:
        note = (note + "\n" if note else "") + f"Tracking ({carrier or 'carrier'}): {tracking}"
    if note:
        r = _woo_write("POST", f"orders/{oid}/notes", {"note": note, "customer_note": False})
        done.append("private note added" if "id" in r else "note FAILED: " + str(r.get("message", r))[:200])
    if status:
        if not _approved(oid[-4:], status):
            done.append(f"status NOT changed: changing it to {status} can email the customer. Tell Matt "
                        f"'order ending in {' '.join(oid[-4:])} to {status}' and wait for his go.")
        else:
            r = _woo_write("PUT", f"orders/{oid}", {"status": status})
            done.append(f"status is now {r.get('status')}" if "id" in r else "status FAILED: " + str(r.get("message", r))[:200])
    return f"order {oid}: " + ("; ".join(done) or "nothing to do (give a note, tracking or status)")


def email_tidy(ids, action="mark_read", account="divinetribe"):
    """Mark read or archive. Both undo with one click in Gmail; trash and spam stay Matt's."""
    if action not in ("mark_read", "archive"):
        return "only mark_read or archive. Trash and spam are Matt's call."
    ids = [i.strip() for i in (ids.split(",") if isinstance(ids, str) else ids) if str(i).strip()]
    d = _hq("/api/email/action", {"ids": ids, "action": action, "account": account})
    return json.dumps(d)[:300]


_CHECKLIST = []


def checklist(items=None, done=None):
    """The model's own task list for a long job. items = replace the list; done = numbers finished."""
    global _CHECKLIST
    if items:
        if isinstance(items, str):
            items = [x.strip(" -*") for x in items.splitlines() if x.strip()]
        _CHECKLIST = [[str(x), False] for x in items]
    for n in (done if isinstance(done, list) else [done] if done else []):
        try:
            _CHECKLIST[int(n) - 1][1] = True
        except (ValueError, IndexError):
            pass
    if not _CHECKLIST:
        return "checklist is empty. Pass items to start one."
    left = sum(1 for _, d in _CHECKLIST if not d)
    return "\n".join(f"{i}. [{'x' if d else ' '}] {t}" for i, (t, d) in enumerate(_CHECKLIST, 1)) + \
        (f"\n{left} left. Keep going with the first open one." if left else "\nAll done. Tell Matt the result.")


def songforge_status():
    """Customer song jobs come first: check before any heavy model or render work."""
    import urllib.request
    out = []
    for name, url in (("this Mac", "http://127.0.0.1:8767/api/status"),):
        try:
            with urllib.request.urlopen(url, timeout=8) as r:
                d = json.loads(r.read() or b"{}")
            out.append(f"{name}: up, jobs_running={d.get('jobs_running')}, queued={d.get('queued', d.get('jobs_queued'))}")
        except Exception as e:
            out.append(f"{name}: not answering ({type(e).__name__})")
    return "\n".join(out) + "\nIf jobs_running > 0, do not start heavy model or render work."


HQ_TOOLS += [
    {"name": "Products", "description": ("Search the store catalog by words or product id. Lists each product's "
                                         "variations (option, price, stock) too. Use before saying we don't carry something."),
     "parameters": {"type": "object", "properties": {"search": {"type": "string"}}, "required": ["search"]}},
    {"name": "Invoice", "description": ("Make a pending WooCommerce invoice. First call WITHOUT create to get a preview, "
                                        "show Matt the preview with the total, and only after he says go call again with create=true. "
                                        "Address comes from the customer's last order. Opens the invoice on Matt's screen."),
     "parameters": {"type": "object", "properties": {
         "email": {"type": "string", "description": "Customer email."},
         "items": {"type": "array", "description": "[{product_id, variation_id (if it has options), quantity, price (only to override)}]",
                   "items": {"type": "object"}},
         "customer_note": {"type": "string", "description": "Free items or notes shown on the invoice."},
         "shipping": {"type": "number", "description": "Shipping charge, if any."},
         "create": {"type": "boolean", "description": "true only after Matt approved the preview."}},
         "required": ["email", "items"]}},
    {"name": "OrderUpdate", "description": ("Add a private note or tracking to an order (any time). Change its status only "
                                            "after Matt says go, because that can email the customer."),
     "parameters": {"type": "object", "properties": {
         "order_id": {"type": "string"}, "note": {"type": "string"}, "status": {"type": "string"},
         "tracking": {"type": "string"}, "carrier": {"type": "string"}}, "required": ["order_id"]}},
    {"name": "EmailTidy", "description": "Mark emails read or archive them (ids from Inbox). Automated/noreply mail can be marked read without asking.",
     "parameters": {"type": "object", "properties": {
         "ids": {"type": "array", "items": {"type": "string"}},
         "action": {"type": "string", "description": "mark_read or archive"},
         "account": {"type": "string"}}, "required": ["ids"]}},
    {"name": "Checklist", "description": ("Your own task list for any job with 3+ steps. Start it with items, tick steps "
                                          "off with done=[numbers]. Call with nothing to see what's left."),
     "parameters": {"type": "object", "properties": {
         "items": {"type": "array", "items": {"type": "string"}},
         "done": {"type": "array", "items": {"type": "integer"}}}, "required": []}},
    {"name": "SongForgeStatus", "description": "Is Song Forge busy with customer jobs? Check before heavy model or render work.",
     "parameters": {"type": "object", "properties": {}, "required": []}},
]
HQ_DISPATCH.update({
    "Products": products, "Invoice": invoice, "OrderUpdate": order_update,
    "EmailTidy": email_tidy, "Checklist": checklist, "SongForgeStatus": songforge_status,
})


# ─── texts on the business line, card holds, code map (2026-10-16 late) ───

def voice_texts(phone="", days=7):
    """Google Voice (707-677-8883) texts and voicemails. They land as mail on divinetribe1,
    and the HQ triage files them under mark_read, so they look like junk. They are customers."""
    days = max(1, min(int(days or 7), 90))
    want = _re.sub(r"\D", "", str(phone or ""))
    d10 = want[-7:] if len(want) >= 7 else ""
    q = f'(subject:"text message" OR subject:voicemail) newer_than:{days}d'
    d = _hq("/api/gmail/search?" + _up.urlencode({"q": q, "account": "divinetribe1", "max": 50, "full": 1}), timeout=60)
    if "error" in d:
        return "ERROR: " + str(d["error"])
    msgs = d.get("messages", [])
    if d10:
        # match on the last 7 digits of the number in the subject: works for +92 52 ... and (904) ... alike
        # (2026-10-16 sim: Grok passed "+92524592815" and a 10-digit match missed it)
        msgs = [m for m in msgs if _re.sub(r"\D", "", m.get("subject", "")).endswith(d10)]
    else:
        msgs = [m for m in msgs if not m.get("subject", "").lower().startswith("re:")]
    if not msgs:
        return f"no Google Voice texts or voicemails in the last {days} days" + (f" from {phone}" if d10 else "")
    if d10:
        # one person: the whole conversation, including Matt's replies, oldest first
        convo = _re.sub(r"(?s)YOUR ACCOUNT <https://voice\.google\.com>.*?94043 USA", "", email_thread(msgs[0]["id"], "divinetribe1"))
        convo = _re.sub(r"<https://voice\.google\.com>\n?", "", convo)
        return convo + \
            "\n\nTo answer a text, draft it for Matt. Customer texts go out with TextSend (SMS from the mini), never from Google Voice."
    seen, out = set(), []
    for m in msgs:
        who = _re.sub(r".*from\s*", "", m.get("subject", ""))
        if who in seen:
            continue
        seen.add(who)
        body = _re.sub(r"<https?://[^>]+>|https://voice\.google\.com\S*|play message|YOUR ACCOUNT.*", " ",
                       m.get("body", m.get("snippet", "")), flags=_re.S)
        kind = "voicemail" if "voicemail" in m.get("subject", "").lower() else "text"
        out.append(f"{kind} from {who} (id={m['id']}): {' '.join(body.split())[:300]}")
    return (f"{len(out)} people texted or left voicemail in the last {days} days (newest first):\n" + "\n".join(out)
            + "\nCall VoiceTexts with a phone number for that whole conversation.")


def card_holds(action="list", txn_id=""):
    """Authorize.net held charges, through the shop PC (the API keys live only there)."""
    action = (action or "list").lower()
    if action == "list":
        return pc_run('python "$env:APPDATA\\ineedhemp\\authnet_api.py"')
    if action not in ("approve", "decline") or not str(txn_id).isdigit():
        return "action is list, approve or decline; approve/decline need the numeric txn_id from list"
    if not _approved(str(txn_id)[-4:]):
        return (f"NOT DONE. {action} moves money. Tell Matt the customer, amount and the transaction ending in "
                f"{' '.join(str(txn_id)[-4:])}, and wait for his go.")
    return pc_run(f'python "$env:APPDATA\\ineedhemp\\authnet_api.py" {action} {int(txn_id)}')


def code_map(action, symbol="", path=""):
    """codegraph: where a function lives, what calls it, what breaks if it changes."""
    import shutil
    cg = shutil.which("codegraph") or "/opt/homebrew/bin/codegraph"
    if not os.path.exists(cg):
        return "codegraph is not installed on this machine; use Grep instead"
    root = os.path.abspath(os.path.expanduser(path or os.getcwd()))
    if not os.path.exists(root):
        # models guess the home folder (Grok wrote /Users/mattmacosko); keep the rest of the path
        fixed = _re.sub(r"^/Users/[^/]+", os.path.expanduser("~"), root)
        if not os.path.exists(fixed):
            return f"no folder {root} on this machine (home is {os.path.expanduser('~')})"
        root = fixed
    top = root
    while top != "/" and not os.path.isdir(os.path.join(top, ".codegraph")):
        top = os.path.dirname(top)
    if action == "index":
        # already mapped: bring it up to date; new: build it
        r = _sp.run([cg, "sync", top] if top != "/" else [cg, "init", root], capture_output=True, text=True, timeout=600)
    elif top == "/":
        return (f"{root} has no code map yet. Call CodeMap with action=index and this path first "
                "(takes a minute on a big project), or use Grep.")
    elif action in ("find", "callers", "callees", "impact"):
        if not symbol:
            return "give a symbol (function or class name)"
        sub = "query" if action == "find" else action
        r = _sp.run([cg, sub, symbol, "-p", top], capture_output=True, text=True, timeout=120)
    elif action == "files":
        r = _sp.run([cg, "files", "-p", top], capture_output=True, text=True, timeout=120)
    else:
        return "action is find, callers, callees, impact, files or index"
    out = _re.sub(r"\x1b\[[0-9;]*[mK]", "", (r.stdout or "") + (r.stderr or ""))
    out = "\n".join(l for l in out.splitlines() if not _re.search(r"[░█]|^\s*│?\s*$", l)).strip()
    return out[-8000:] or "[no results]"


HQ_TOOLS += [
    {"name": "VoiceTexts", "description": ("Customer texts and voicemails to the Google Voice business line. No phone = who "
                                           "texted lately; a phone = that whole conversation. Check before replying to any order."),
     "parameters": {"type": "object", "properties": {
         "phone": {"type": "string"}, "days": {"type": "integer", "description": "How far back, default 7."}}, "required": []}},
    {"name": "CardHolds", "description": ("Authorize.net: list held/fraud-review charges and unsettled count. approve/decline "
                                          "a held charge only after Matt says go on that exact one."),
     "parameters": {"type": "object", "properties": {
         "action": {"type": "string", "description": "list (default), approve, decline"},
         "txn_id": {"type": "string"}}, "required": []}},
    {"name": "CodeMap", "description": ("Code intelligence for a project folder: find where a function/class is, who calls it, "
                                        "what it calls, what a change would break. Faster and surer than grep for code."),
     "parameters": {"type": "object", "properties": {
         "action": {"type": "string", "description": "find, callers, callees, impact, files, or index (first time)"},
         "symbol": {"type": "string"}, "path": {"type": "string", "description": "Project folder; default the current one."}},
         "required": ["action"]}},
]
HQ_DISPATCH.update({"VoiceTexts": voice_texts, "CardHolds": card_holds, "CodeMap": code_map})


# ─── whole-computer search (2026-10-16 late) ───
# Matt: "if I ask any of them to search for something on my computer, could they do it anywhere?"
# Grep/Glob only cover one folder and a home-wide grep times out; Spotlight answers in under a second.

_FIND_NOISE = _re.compile(r"/(node_modules|\.git|Library/Caches|build/intermediates|__pycache__|\.Trash|site-packages|\.venv|venv|[^/]*_env|dist-packages|\.cache)/|\.bak[-.]")


def find_on_computer(query, by="anything", folder="", machine="this"):
    """Spotlight search over the whole Mac: file names, and the words inside documents,
    emails, PDFs and notes. Newest first."""
    q = str(query or "").strip()
    if not q:
        return "give words to look for"
    if WIN:
        return "Spotlight is a Mac thing; on the PC use Grep with a folder."
    args, _mini_t = ["mdfind"], {}
    if folder:
        args += ["-onlyin", os.path.expanduser(folder)]
    args += (["-name", q] if by == "name" else [q])
    if machine == "mini" and _this_mac() != "mini":
        import shlex
        # newest first, sorted on the mini itself (its files' dates aren't readable from here)
        out = _on_mini(" ".join(shlex.quote(a) for a in args) + " 2>/dev/null | head -2000 | tr '\\n' '\\0' | "
                       "xargs -0 stat -f '%m\t%N' 2>/dev/null | sort -rn", timeout=40)
        stamped = [l.split("\t", 1) for l in out.splitlines() if "\t" in l]
        paths = [p for _, p in stamped]
        _mini_t = {p: float(t) for t, p in stamped if t.isdigit()}
    else:
        r = _sp.run(args, capture_output=True, text=True, timeout=40)
        paths = r.stdout.splitlines()
    paths = [p for p in paths if p.startswith("/") and not _FIND_NOISE.search(p)]
    if not paths:
        return (f"nothing on {machine if machine == 'mini' else 'this Mac'} matches {q!r}"
                + (" by name; try by=anything to search inside files too" if by == "name" else ""))
    def mtime(p):
        if machine == "mini" and _this_mac() != "mini":
            return _mini_t.get(p, 0)
        try:
            return os.path.getmtime(p)
        except OSError:
            return 0
    if machine != "mini" or _this_mac() == "mini":
        paths.sort(key=mtime, reverse=True)
    out = [f"{time.strftime('%Y-%m-%d', time.localtime(mtime(p))) if mtime(p) else '':10} {p}" for p in paths[:40]]
    return (f"{len(paths)} matches for {q!r}" + (f" ({len(paths) - 40} more not shown, narrow it with folder or more words)" if len(paths) > 40 else "")
            + ":\n" + "\n".join(out) + "\nRead a file to see inside it.")


HQ_TOOLS += [
    {"name": "FindOnComputer", "description": ("Search the WHOLE computer in a second (Spotlight): file names and the words "
                                               "inside documents, PDFs, notes and mail. Use this when Matt asks to find something on his "
                                               "computer and you don't know the folder. machine=mini searches the Mac mini."),
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string", "description": "Words to find."},
         "by": {"type": "string", "description": "anything (default: names and contents) or name"},
         "folder": {"type": "string", "description": "Optional: only look inside this folder."},
         "machine": {"type": "string", "description": "this (default) or mini"}}, "required": ["query"]}},
]
HQ_DISPATCH.update({"FindOnComputer": find_on_computer})
