"""
analytics.py — Pure-math & lightweight-library analytics engine.

Five independent modules, zero external API calls, zero NLTK/RAKE dependency:

  1. viral_score()            — WPM + hook words + dialogue density → 0-100 score
  2. extract_tags_from_text() — Hindi Counter-based keyword extractor (stdlib only)
     extract_tags()           — same, but takes a full transcript dict (compat wrapper)
  3. generate_clickbait_titles() — rule-based Hindi template filler
  4. clip_analytics()         — runs 2+3+score strictly on ONE clip's transcript window
  5. dominant_color()         — Pillow pixel histogram → dominant hex colour

Why Counter instead of RAKE-NLTK:
  RAKE was designed for English and relies on English stopword lists and
  whitespace/punctuation tokenisation rules that break on Devanagari script.
  It consistently returns zero phrases for Hindi text.  A simple frequency
  counter with a hand-curated Hindi stopword set works correctly on any
  Devanagari text and has zero extra dependencies.
"""

import os
import re
import colorsys
from collections import Counter
from typing import List, Tuple

# Pillow for image analysis
from PIL import Image

# ---------------------------------------------------------------------------
# Hook words (same set as clipper.py — single source of truth via import)
# ---------------------------------------------------------------------------
from clipper import HOOK_WORDS, IDEAL_WPM_LOW, IDEAL_WPM_HIGH


def _normalise(word: str) -> str:
    return re.sub(r"[^\wऀ-ॿ]", "", word.lower())


# ---------------------------------------------------------------------------
# 1. Viral Score
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Zero-filled breakdown — returned whenever a clip has too few words to score.
# Every key that format_score_breakdown() reads MUST be present here.
# ---------------------------------------------------------------------------
_ZERO_BREAKDOWN: dict = {
    "wpm":          0.0,
    "wpm_pts":      0,
    "density_pts":  0,
    "hook_count":   0,
    "hook_pts":     0,
    "clarity_pts":  0,
}

# Minimum words required before we attempt real scoring.
# Fewer words → WPM is meaningless and RAKE will crash / return garbage.
_MIN_WORDS_TO_SCORE = 3


def viral_score(transcript: dict, clip_start: float, clip_end: float) -> dict:
    """
    Calculate a Viral Score (0-100) for the selected clip.

    Scoring breakdown:
      - WPM Score          (30 pts) — peaks at 130-180 WPM
      - Dialogue Density   (35 pts) — words-per-second vs max realistic rate
      - Hook Word Count    (25 pts) — hooks found anywhere in the clip
      - Language Clarity   (10 pts) — average whisper word probability

    Returns dict with "score" (int), "label" (str), and "breakdown" (dict).
    All breakdown keys are ALWAYS present (uses _ZERO_BREAKDOWN as a base),
    so callers can safely do bd.get('wpm', 0) or bd['wpm'] without crashing.
    """
    # ── Collect words in clip window ─────────────────────────────────────────
    all_words = []
    for seg in transcript.get("segments", []):
        for w in seg.get("words", []):
            if clip_start <= w["start"] < clip_end:
                all_words.append(w)

    clip_dur = clip_end - clip_start

    # ── Guard: too few words to produce meaningful metrics ───────────────────
    # Return a zero-filled result so the UI displays "0/100 — No Speech"
    # instead of crashing with a ZeroDivisionError or KeyError downstream.
    if len(all_words) < _MIN_WORDS_TO_SCORE or clip_dur <= 0:
        return {
            "score":     0,
            "label":     "🔇 No Speech Detected",
            "breakdown": dict(_ZERO_BREAKDOWN),   # fresh copy — never mutate the template
        }

    # ── WPM ─────────────────────────────────────────────────────────────────
    wpm = (len(all_words) / clip_dur) * 60

    if IDEAL_WPM_LOW <= wpm <= IDEAL_WPM_HIGH:
        wpm_pts = 30
    elif wpm < IDEAL_WPM_LOW:
        wpm_pts = int(30 * max(0, wpm / IDEAL_WPM_LOW))
    else:
        # Penalise very fast speech (hard to read subtitles)
        wpm_pts = int(30 * max(0, 1.0 - (wpm - IDEAL_WPM_HIGH) / 120.0))

    # ── Dialogue Density ────────────────────────────────────────────────────
    density     = min(1.0, len(all_words) / max(1.0, clip_dur * 4.0))
    density_pts = int(35 * density)

    # ── Hook Words ──────────────────────────────────────────────────────────
    hook_count = sum(1 for w in all_words if _normalise(w["word"]) in HOOK_WORDS)
    hook_pts   = min(25, int(25 * (1 - 1.0 / (1 + hook_count * 0.8))))

    # ── Language Clarity ────────────────────────────────────────────────────
    avg_prob    = sum(w.get("probability", 0.8) for w in all_words) / len(all_words)
    clarity_pts = int(10 * avg_prob)

    total = wpm_pts + density_pts + hook_pts + clarity_pts

    if total >= 80:
        label = "🔥 Highly Viral"
    elif total >= 60:
        label = "📈 Good Potential"
    elif total >= 40:
        label = "🆗 Average"
    else:
        label = "📉 Low Engagement"

    return {
        "score": total,
        "label": label,
        "breakdown": {
            "wpm":          round(wpm, 1),
            "wpm_pts":      wpm_pts,
            "density_pts":  density_pts,
            "hook_count":   hook_count,
            "hook_pts":     hook_pts,
            "clarity_pts":  clarity_pts,
        },
    }


# ---------------------------------------------------------------------------
# 2. Hindi Keyword Extraction  (Counter-based, zero external dependencies)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Combined Hindi + English stopword list.
#
# WHY ENGLISH WORDS ARE NEEDED:
#   faster-whisper with language="hi" still transcribes code-switched speech
#   where the speaker mixes English nouns and verbs into Hindi sentences
#   (Hinglish).  When the SOURCE audio is pure English (e.g. a FIFA broadcast),
#   the entire transcript comes out in English.  Without English stopwords the
#   Counter picks up generic verbs like "having", "scored", "feels" and injects
#   them into Hindi title templates — producing nonsense like
#   "🔥 having और scored का असली सच" instead of "🔥 Mbappe और France का असली सच".
#
#   The solution is NOT to change the Hindi-lock strategy (that stays for
#   Urdu prevention) but to add a comprehensive English function-word list so
#   only content words (proper nouns, sport terms, player names) survive.
# ---------------------------------------------------------------------------
_HINDI_STOPWORDS: frozenset = frozenset({

    # ── Hindi: Conjunctions & particles ──────────────────────────────────────
    "और", "या", "तो", "भी", "ही", "तक", "बस", "अब", "फिर", "जब",
    "तब", "कब", "यहाँ", "वहाँ", "जहाँ", "जो", "जिस", "जिसे", "जिसमें",

    # ── Hindi: Pronouns ───────────────────────────────────────────────────────
    "यह", "वह", "ये", "वे", "मैं", "हम", "तुम", "आप", "वो",
    "इसे", "उसे", "इनको", "उनको", "इनसे", "उनसे", "इसमें", "उसमें",

    # ── Hindi: Postpositions / case markers ───────────────────────────────────
    "में", "की", "के", "को", "से", "ने", "पर", "का", "द्वारा",
    "लिए", "तरफ", "साथ", "बाद", "पहले", "ऊपर", "नीचे", "आगे", "पीछे",

    # ── Hindi: Auxiliary verbs & common verb forms ────────────────────────────
    "है", "हैं", "था", "थी", "थे", "हो", "हुआ", "हुई", "हुए",
    "कर", "करना", "किया", "की", "करते", "करती", "होना", "होता",
    "होती", "होते", "रहा", "रही", "रहे", "गया", "गई", "गए",
    "जाना", "जाता", "जाती", "जाते", "देना", "लेना", "लिया",

    # ── Hindi: Articles / determiners / numerals as function words ────────────
    "एक", "इस", "उस", "इन", "उन", "कुछ", "सब", "बहुत", "कई",
    "अपना", "अपनी", "अपने", "हर", "कोई",

    # ── Hindi: Discourse markers ──────────────────────────────────────────────
    "अरे", "हाँ", "नहीं", "नही", "मत", "मगर", "लेकिन",
    "परंतु", "क्योंकि", "इसलिए", "ताकि",

    # ── Hindi: Common standalone suffix tokens ────────────────────────────────
    "वाले", "वाली", "वाला",

    # ── English: Articles ─────────────────────────────────────────────────────
    "a", "an", "the",

    # ── English: Pronouns ─────────────────────────────────────────────────────
    "i", "me", "my", "myself",
    "you", "your", "yourself",
    "he", "him", "his", "himself",
    "she", "her", "hers", "herself",
    "it", "its", "itself",
    "we", "us", "our", "ours", "ourselves",
    "they", "them", "their", "theirs", "themselves",
    "who", "whom", "whose", "which", "what",
    "this", "that", "these", "those",

    # ── English: Conjunctions & subordinators ────────────────────────────────
    "and", "or", "but", "nor", "so", "yet", "for",
    "if", "then", "because", "since", "while", "although", "though",
    "as", "when", "where", "whether", "than", "until", "unless",
    "after", "before", "once", "even",

    # ── English: Prepositions ─────────────────────────────────────────────────
    "in", "on", "at", "to", "of", "from", "by", "with", "about",
    "into", "through", "during", "against", "between", "among",
    "along", "following", "across", "behind", "beyond", "plus",
    "except", "up", "down", "out", "off", "over", "under",
    "around", "near", "without", "within", "toward", "towards",
    "upon", "onto", "per", "via", "amid",

    # ── English: Auxiliary & modal verbs ─────────────────────────────────────
    "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having",
    "do", "does", "did",
    "will", "would", "could", "should", "may", "might",
    "shall", "can", "must", "need", "dare", "ought",

    # ── English: Common content-free verbs (Hinglish broadcast speech) ────────
    "said", "says", "say", "saying",
    "go", "goes", "gone", "went", "going",
    "come", "comes", "came", "coming",
    "get", "gets", "got", "getting",
    "make", "makes", "made", "making",
    "see", "sees", "saw", "seen", "seeing",
    "know", "knows", "knew", "known", "knowing",
    "think", "thinks", "thought", "thinking",
    "take", "takes", "took", "taken", "taking",
    "give", "gives", "gave", "given", "giving",
    "put", "puts", "putting",
    "look", "looks", "looked", "looking",
    "feel", "feels", "felt", "feeling",
    "want", "wants", "wanted", "wanting",
    "use", "used", "using",
    "try", "tries", "tried", "trying",
    "keep", "kept", "keeping",
    "let", "lets", "letting",
    "seem", "seems", "seemed", "seeming",
    "show", "shows", "showed", "shown", "showing",
    "turn", "turns", "turned", "turning",
    "move", "moves", "moved", "moving",
    "play", "plays", "played", "playing",   # too generic in football commentary
    "score", "scored", "scoring",
    "call", "calls", "called", "calling",
    "ask", "asks", "asked", "asking",
    "tell", "tells", "told", "telling",
    "hear", "hears", "heard", "hearing",
    "run", "runs", "ran", "running",
    "leave", "leaves", "left", "leaving",
    "start", "starts", "started", "starting",
    "stop", "stops", "stopped", "stopping",
    "bring", "brings", "brought", "bringing",
    "hold", "holds", "held", "holding",
    "stand", "stands", "stood", "standing",
    "send", "sends", "sent", "sending",
    "set", "sets", "setting",
    "meet", "meets", "met", "meeting",
    "win", "wins", "won", "winning",       # too generic — "winning team" = noise
    "lose", "loses", "lost", "losing",
    "find", "finds", "found", "finding",
    "write", "writes", "wrote", "written",
    "read", "reads", "reading",
    "talk", "talks", "talked", "talking",
    "walk", "walks", "walked", "walking",
    "watch", "watches", "watched", "watching",
    "live", "lives", "lived", "living",
    "work", "works", "worked", "working",
    "happen", "happens", "happened",
    "hit", "hits", "hitting",
    "kick", "kicks", "kicked", "kicking",
    "pass", "passes", "passed", "passing",

    # ── English: Adverbs & degree words (filler) ─────────────────────────────
    "not", "no", "never", "always", "often", "sometimes",
    "just", "only", "also", "even", "still", "already", "yet",
    "very", "quite", "really", "actually", "basically", "literally",
    "more", "most", "less", "least", "much", "many",
    "well", "now", "then", "here", "there", "again",
    "however", "therefore", "thus", "hence", "indeed",
    "maybe", "perhaps", "probably", "certainly",
    "back", "away", "too", "rather", "nearly", "almost",
    "especially", "particularly", "simply", "clearly",
    "definitely", "absolutely", "completely", "totally",
    "exactly", "right", "anyway", "somewhere", "somehow",

    # ── English: Quantifiers / determiners ───────────────────────────────────
    "all", "both", "each", "every", "few", "some", "any",
    "other", "another", "such", "same", "own", "enough",
    "one", "two", "three", "four", "five",
    "first", "second", "third", "last", "next",

    # ── English: Common adjectives that are pure filler in commentary ─────────
    "good", "great", "big", "little", "new", "old", "right", "wrong",
    "long", "high", "low", "early", "late", "young", "able", "real",
    "sure", "true", "full", "free", "open", "small", "large",
    "best", "better", "worse", "worst", "different", "important",
    "possible", "available", "main", "major", "whole", "entire",

    # ── English: Reporting / broadcast filler phrases ────────────────────────
    "like", "just", "okay", "oh", "ah", "yeah", "yes",
    "um", "uh", "er", "so", "now", "well", "right",
    "thing", "things", "way", "ways", "time", "times",
    "year", "years", "day", "days", "people", "person",
    "number", "lot", "lots", "kind", "sort", "type",
    "place", "point", "part", "side", "end", "bit",
    "guy", "guys", "man", "men", "boy", "boys",
    "game", "games",   # too generic; specific game names ARE kept
})

# Devanagari-aware tokeniser: split on anything that is NOT a Devanagari
# character or a basic Latin letter (to handle code-switched words).
_TOKEN_RE = re.compile(r"[^ऀ-ॿa-zA-Z]+")


def extract_tags_from_text(text: str, top_n: int = 5) -> List[str]:
    """
    Extract the top-N most frequent content words from Hindi (Devanagari) text.

    Algorithm  (stdlib only — no RAKE, no NLTK):
      1. Tokenise on non-Devanagari / non-Latin boundaries.
      2. Drop tokens that are in _HINDI_STOPWORDS or shorter than 2 characters.
      3. Count surviving tokens with collections.Counter.
      4. Return the top_n most common tokens, most-frequent first.

    Works correctly on:
      • Pure Devanagari (Hindi transcripts with language="hi")
      • Romanised Hindi / code-switched speech (Latin characters preserved)
      • Empty or very short text (returns [] gracefully)

    Args:
        text:  Raw transcript text for one clip window.
        top_n: Maximum number of keywords to return.

    Returns:
        List of keyword strings, most-frequent first.
    """
    if not text or not text.strip():
        return []

    tokens = _TOKEN_RE.split(text)

    # Filter stopwords and very short tokens (single chars are noise)
    content = [
        t for t in tokens
        if len(t) >= 2 and t not in _HINDI_STOPWORDS
    ]

    if not content:
        return []

    counts   = Counter(content)
    keywords = [word for word, _ in counts.most_common(top_n)]
    return keywords


def extract_tags(transcript: dict, top_n: int = 5) -> List[str]:
    """
    Extract tags from a full transcript dict (backward-compatible wrapper).
    Calls extract_tags_from_text() on transcript['full_text'].
    """
    text = transcript.get("full_text", "")
    return extract_tags_from_text(text, top_n=top_n)


# ---------------------------------------------------------------------------
# 2b. Clickbait Title Generator — Hindi templates, rule-based, zero LLM
# ---------------------------------------------------------------------------

# Hindi title templates.  {k1} and {k2} are filled by the top extracted
# keywords.  {k3} is available as a fallback slot but not used by default.
# Ordered so that templates requiring only {k1} appear after dual-keyword
# ones — this ensures variety when keywords are abundant.
_TITLE_TEMPLATES: List[str] = [
    # Dual-keyword templates (use both k1 and k2)
    "🔥 {k1} और {k2} का असली सच",
    "😱 {k1} और {k2} — जो कोई नहीं बताता!",
    "⚡ {k1} vs {k2} — कौन जीतेगा?",
    "💥 {k2} की वजह से बदल गया {k1} का खेल",
    # Single-keyword templates (only k1)
    "😮 {k1} के बारे में जो कोई नहीं बताता",
    "⚡ 60 सेकंड में समझें {k1} का पूरा खेल",
    "🤫 {k1} का वो राज़ जो छुपाया जाता है",
    "🔥 बस यही एक {k1} की बात जान लो",
    "👀 {k1} की सच्चाई जानकर हैरान हो जाओगे",
    "💡 {k1} को इस तरह देखा कभी नहीं होगा",
]

# Hindi-language generic fallback used when no keywords are available at all
_HINDI_FALLBACK_TITLE = "🔥 यह वीडियो ज़रूर देखें — जानकारी जो बदल दे नज़रिया"


def generate_clickbait_titles(tags: List[str], count: int = 3) -> List[str]:
    """
    Generate `count` catchy Hindi title strings from extracted keywords.

    Strategy:
      - Pad the keyword list with neutral Hindi fallback words so templates
        never fail due to missing slots.
      - Cycle through _TITLE_TEMPLATES until `count` titles are collected.
      - If templates are exhausted (shouldn't happen with 10 templates and
        count=3), fill the remainder with a generic Hindi clickbait phrase.
      - Pure string formatting — no model, no API.

    Args:
        tags:  List of Hindi keywords from extract_tags_from_text().
        count: Number of titles to generate (default 3).

    Returns:
        List of ready-to-display Hindi title strings.
    """
    # Fallback slots so {k1} / {k2} are always resolvable
    padded = list(tags) + ["यह विषय", "इस बात", "इसे"]
    k1 = padded[0]
    k2 = padded[1]
    k3 = padded[2]

    titles: List[str] = []
    for template in _TITLE_TEMPLATES:
        try:
            title = template.format(k1=k1, k2=k2, k3=k3)
            titles.append(title)
        except (KeyError, IndexError):
            continue
        if len(titles) == count:
            break

    # Safety net — should never trigger with 10 templates and count=3
    while len(titles) < count:
        titles.append(_HINDI_FALLBACK_TITLE)

    return titles[:count]


# ---------------------------------------------------------------------------
# 2c. Per-Clip Combined Analytics  (Fix 2 — individual, not global)
# ---------------------------------------------------------------------------

def clip_analytics(
    transcript: dict,
    clip_start: float,
    clip_end: float,
    tags_top_n: int = 5,
    titles_count: int = 3,
) -> dict:
    """
    Run ALL analytics (viral score, SEO tags, clickbait titles) using ONLY
    the words that fall within [clip_start, clip_end].

    This is the correct per-clip entry point.  It must NOT use the full
    transcript text — doing so would pollute tags/titles with content from
    other parts of the video.

    Args:
        transcript:    Full transcript dict from transcriber.transcribe().
        clip_start:    Start of this clip in the source video (seconds).
        clip_end:      End of this clip in the source video (seconds).
        tags_top_n:    How many RAKE tags to extract (default 5).
        titles_count:  How many clickbait titles to generate (default 3).

    Returns:
        {
          "score":        int,          # 0-100 viral score
          "label":        str,          # emoji + label string
          "breakdown":    dict,         # WPM, density, hook, clarity pts
          "tags":         List[str],    # RAKE keywords from THIS clip only
          "tags_display": str,          # formatted "#tag1, #tag2, …" string
          "titles":       List[str],    # 3 clickbait title strings
          "titles_display": str,        # numbered multiline string for UI
          "clip_text":    str,          # raw words from this clip (debug)
        }
    """
    # ── Step 1: extract words strictly within this clip's time window ────────
    clip_words_dicts: List[dict] = []
    for seg in transcript.get("segments", []):
        for w in seg.get("words", []):
            if clip_start <= w["start"] < clip_end:
                clip_words_dicts.append(w)

    # Build plain-text from clip words — used for keyword extraction
    clip_text = " ".join(w["word"] for w in clip_words_dicts)

    # ── Step 2: viral score (already filters by start/end internally) ────────
    vscore = viral_score(transcript, clip_start, clip_end)

    # ── Step 3: Counter-based Hindi keywords from this clip's text only ──────
    tags = extract_tags_from_text(clip_text, top_n=tags_top_n)
    tags_display = (
        "  ".join(f"#{t.replace(' ', '')}" for t in tags)
        if tags else "(no keywords detected in this clip)"
    )

    # ── Step 4: clickbait titles from this clip's keywords ───────────────────
    titles = generate_clickbait_titles(tags, count=titles_count)
    titles_display = "\n".join(f"{i+1}.  {t}" for i, t in enumerate(titles))

    return {
        "score":          vscore["score"],
        "label":          vscore["label"],
        "breakdown":      vscore["breakdown"],
        "tags":           tags,
        "tags_display":   tags_display,
        "titles":         titles,
        "titles_display": titles_display,
        "clip_text":      clip_text,
    }


def format_score_breakdown(analytics: dict, clip_idx: int,
                            clip_start: float, clip_end: float) -> str:
    """
    Format a clip_analytics() result into the multi-line score string
    shown in the UI Textbox.  Kept in analytics.py so app.py stays thin.

    Deliberately uses .get() with safe defaults throughout so this function
    never raises a KeyError regardless of what analytics dict it receives —
    including the zeroed-out fallback dict used when a clip has no speech.
    """
    # Pull breakdown safely; fall back to the zero template if key is absent
    bd  = analytics.get("breakdown") or {}
    dur = round(clip_end - clip_start, 1)

    score = analytics.get("score", 0)
    label = analytics.get("label", "—")

    wpm         = bd.get("wpm",         0.0)
    wpm_pts     = bd.get("wpm_pts",     0)
    density_pts = bd.get("density_pts", 0)
    hook_count  = bd.get("hook_count",  0)
    hook_pts    = bd.get("hook_pts",    0)
    clarity_pts = bd.get("clarity_pts", 0)

    return (
        f"Clip #{clip_idx}  ·  {clip_start:.1f}s → {clip_end:.1f}s  ({dur}s)\n"
        f"{'─' * 38}\n"
        f"  Score       {score}/100  {label}\n\n"
        f"  WPM         {wpm}  ({wpm_pts} pts)\n"
        f"  Density     {density_pts} pts\n"
        f"  Hook Words  {hook_count} found  ({hook_pts} pts)\n"
        f"  Clarity     {clarity_pts} pts"
    )


# ---------------------------------------------------------------------------
# 3. Dominant Colour Extraction
# ---------------------------------------------------------------------------

def dominant_color(image_path: str, palette_size: int = 16) -> str:
    """
    Find the perceptually dominant (most saturated, non-grey) colour
    in an image using Pillow's quantise palette.

    Args:
        image_path: Path to any image file (jpg, png, webp …).
        palette_size: K-colours for quantisation (more = slower, more precise).

    Returns:
        Hex colour string, e.g. "#E63946".
    """
    img = Image.open(image_path).convert("RGB")

    # Resize to max 200×200 for speed — colour distribution is global anyway
    img.thumbnail((200, 200))

    # Quantise to N colours — uses Pillow's median-cut algorithm (C extension, fast)
    quantised = img.quantize(colors=palette_size, method=Image.Quantize.MEDIANCUT)
    palette   = quantised.getpalette()  # flat [R,G,B, R,G,B, ...] list

    # Convert palette to (R,G,B) tuples
    colours: List[Tuple[int, int, int]] = [
        (palette[i], palette[i + 1], palette[i + 2])
        for i in range(0, palette_size * 3, 3)
    ]

    # Rank by saturation (HSV) — pick the most vivid, non-grey colour
    def saturation(rgb: Tuple[int, int, int]) -> float:
        r, g, b = (v / 255.0 for v in rgb)
        _, s, v = colorsys.rgb_to_hsv(r, g, b)
        # Penalise very dark or very light colours
        return s * v * (1 - abs(v - 0.5))

    dominant = max(colours, key=saturation)
    return "#{:02X}{:02X}{:02X}".format(*dominant)


def extract_thumbnail_color(video_path: str, at_second: float = 1.0) -> str:
    """
    Extract a frame from the video at `at_second` and run dominant_color on it.
    Falls back gracefully if video reading fails.
    """
    import cv2, tempfile
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(at_second * fps))
    ret, frame = cap.read()
    cap.release()

    if not ret:
        return "#000000"

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = tmp.name
    cv2.imwrite(tmp_path, frame)

    try:
        color = dominant_color(tmp_path)
    finally:
        os.unlink(tmp_path)

    return color
