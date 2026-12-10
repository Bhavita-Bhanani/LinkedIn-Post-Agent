import os
import re
import urllib.parse
import requests
import streamlit as st
from groq import Groq

# ==============================================================================
# 1. PAGE CONFIGURATION & DEVELOPER SECRETS
# ==============================================================================
st.set_page_config(
    page_title="LinkedIn Post Agent",
    page_icon="💼",
    layout="centered",
    initial_sidebar_state="collapsed",
)


def get_clean_secret(key: str) -> str:
    """Read secret strictly from st.secrets with os.environ fallback, stripping non-ASCII."""
    raw_val = ""
    try:
        if key in st.secrets:
            raw_val = str(st.secrets[key])
    except Exception:
        pass

    if not raw_val:
        raw_val = os.environ.get(key, "")

    # Strip any accidental non-ASCII characters (ord(ch) < 128) to prevent httpx header crashes
    return "".join(ch for ch in raw_val if ord(ch) < 128).strip()


GROQ_API_KEY = get_clean_secret("GROQ_API_KEY")
LINKEDIN_CLIENT_ID = get_clean_secret("LINKEDIN_CLIENT_ID")
LINKEDIN_CLIENT_SECRET = get_clean_secret("LINKEDIN_CLIENT_SECRET")
LINKEDIN_REDIRECT_URI = get_clean_secret("LINKEDIN_REDIRECT_URI")

# ==============================================================================
# 2. LINKEDIN NATIVE FORMATTING ENGINE
# ==============================================================================
def _to_unicode_math(text: str, style: str) -> str:
    """Convert ASCII alphanumeric text into Unicode Mathematical Sans-Serif styles."""
    result = []
    for ch in text:
        code = ord(ch)
        if style == "bold":
            if 65 <= code <= 90:  # A-Z
                result.append(chr(0x1D5D4 + (code - 65)))
            elif 97 <= code <= 122:  # a-z
                result.append(chr(0x1D5EE + (code - 97)))
            elif 48 <= code <= 57:  # 0-9
                result.append(chr(0x1D7EC + (code - 48)))
            else:
                result.append(ch)
        elif style == "italic":
            if 65 <= code <= 90:  # A-Z
                result.append(chr(0x1D608 + (code - 65)))
            elif 97 <= code <= 122:  # a-z
                result.append(chr(0x1D622 + (code - 97)))
            else:
                result.append(ch)
        elif style == "bold_italic":
            if 65 <= code <= 90:  # A-Z
                result.append(chr(0x1D63C + (code - 65)))
            elif 97 <= code <= 122:  # a-z
                result.append(chr(0x1D656 + (code - 97)))
            else:
                result.append(ch)
        else:
            result.append(ch)
    return "".join(result)


def format_for_linkedin(text: str) -> str:
    """Convert Markdown formatting into clean Unicode equivalents for LinkedIn."""
    if not text:
        return ""

    # Remove code fences (```...```) and horizontal rules (---, ***, ___)
    text = re.sub(r"```[a-zA-Z0-9_-]*\n?", "", text)
    text = text.replace("```", "")
    text = re.sub(r"^\s*([-*_]){3,}\s*$", "", text, flags=re.MULTILINE)

    # Convert Markdown headings (# Heading) to Unicode Bold
    text = re.sub(
        r"^\s*#{1,6}\s+(.+)$",
        lambda m: _to_unicode_math(m.group(1).strip(), "bold"),
        text,
        flags=re.MULTILINE,
    )

    # Convert ***bold italic***
    text = re.sub(
        r"\*\*\*(.+?)\*\*\*",
        lambda m: _to_unicode_math(m.group(1), "bold_italic"),
        text,
    )

    # Convert **bold** and __bold__
    text = re.sub(
        r"\*\*(.+?)\*\*|__(.+?)__",
        lambda m: _to_unicode_math(m.group(1) or m.group(2), "bold"),
        text,
    )

    # Convert //highlighted// to Unicode Bold while strictly protecting https:// or http:// URLs
    text = re.sub(
        r"(?<!:)//([^/\n]+?)//",
        lambda m: _to_unicode_math(m.group(1), "bold"),
        text,
    )

    # Convert *italic* and _italic_
    text = re.sub(
        r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)|(?<!_)_(?!_)(.+?)(?<!_)_(?!_)",
        lambda m: _to_unicode_math(m.group(1) or m.group(2), "italic"),
        text,
    )

    # Convert Markdown bullets (- or *) at start of line into clean '• '
    text = re.sub(r"^\s*[-*]\s+", "• ", text, flags=re.MULTILINE)

    # Clean up excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ==============================================================================
# 3. POST CHUNKING ENGINE (< 3,000 CHARS PER LINKEDIN API LIMIT)
# ==============================================================================
def split_into_linkedin_chunks(text: str, max_len: int = 2950) -> list[str]:
    """Split posts > 3,000 chars cleanly along paragraph/sentence boundaries with (1/N) tags."""
    clean_text = text.strip()
    if len(clean_text) < 3000:
        return [clean_text]

    # Reserve space for " (10/10)" suffix
    effective_limit = max_len - 12
    paragraphs = clean_text.split("\n\n")
    raw_chunks = []
    current_chunk = ""

    for para in paragraphs:
        candidate = f"{current_chunk}\n\n{para}".strip() if current_chunk else para
        if len(candidate) <= effective_limit:
            current_chunk = candidate
        else:
            if current_chunk:
                raw_chunks.append(current_chunk)
                current_chunk = ""

            if len(para) <= effective_limit:
                current_chunk = para
            else:
                # Split oversized paragraph by sentence boundaries
                sentences = re.split(r"(?<=[.!?])\s+", para)
                for sentence in sentences:
                    sent_candidate = (
                        f"{current_chunk} {sentence}".strip()
                        if current_chunk
                        else sentence
                    )
                    if len(sent_candidate) <= effective_limit:
                        current_chunk = sent_candidate
                    else:
                        if current_chunk:
                            raw_chunks.append(current_chunk)
                        # Fallback hard slice if a single sentence exceeds limit
                        while len(sentence) > effective_limit:
                            raw_chunks.append(sentence[:effective_limit])
                            sentence = sentence[effective_limit:]
                        current_chunk = sentence

    if current_chunk:
        raw_chunks.append(current_chunk)

    total = len(raw_chunks)
    if total <= 1:
        return raw_chunks

    return [f"{chunk}\n\n({idx + 1}/{total})" for idx, chunk in enumerate(raw_chunks)]


# ==============================================================================
# 4. LINKEDIN OAUTH 2.0 & REST API HELPERS
# ==============================================================================
def build_linkedin_auth_url() -> str:
    params = {
        "response_type": "code",
        "client_id": LINKEDIN_CLIENT_ID,
        "redirect_uri": LINKEDIN_REDIRECT_URI,
        "scope": "openid profile w_member_social",
        "state": "linkedin_post_agent_auth",
    }
    return f"https://www.linkedin.com/oauth/v2/authorization?{urllib.parse.urlencode(params)}"


def handle_oauth_callback():
    """Automatically detect ?code=... in st.query_params, exchange for token, fetch sub ID."""
    query_params = st.query_params
    if "error" in query_params:
        err_desc = query_params.get("error_description", query_params.get("error"))
        st.error(f"LinkedIn Authorization Error: {err_desc}")
        st.query_params.clear()
        return

    code = query_params.get("code")
    if not code or st.session_state.get("li_access_token"):
        return

    with st.spinner("Completing LinkedIn connection..."):
        # 1. Exchange authorization code for access token
        token_url = "https://www.linkedin.com/oauth/v2/accessToken"
        token_payload = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": LINKEDIN_REDIRECT_URI,
            "client_id": LINKEDIN_CLIENT_ID,
            "client_secret": LINKEDIN_CLIENT_SECRET,
        }
        token_resp = requests.post(
            token_url,
            data=token_payload,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=20,
        )

        if token_resp.status_code != 200:
            st.error(
                f"Token Exchange Failed (HTTP {token_resp.status_code}):\n\n{token_resp.text}"
            )
            st.query_params.clear()
            return

        access_token = token_resp.json().get("access_token")
        if not access_token:
            st.error(f"No access_token returned in response: {token_resp.text}")
            st.query_params.clear()
            return

        # 2. Fetch user profile via OpenID Connect userinfo endpoint
        userinfo_resp = requests.get(
            "https://api.linkedin.com/v2/userinfo",
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=20,
        )

        if userinfo_resp.status_code != 200:
            st.error(
                f"Failed to fetch LinkedIn profile (HTTP {userinfo_resp.status_code}):\n\n{userinfo_resp.text}"
            )
            st.query_params.clear()
            return

        profile = userinfo_resp.json()
        sub_id = profile.get("sub")
        full_name = profile.get("name") or (
            f"{profile.get('given_name', '')} {profile.get('family_name', '')}".strip()
            or "LinkedIn Member"
        )

        st.session_state["li_access_token"] = access_token
        st.session_state["li_sub"] = sub_id
        st.session_state["li_name"] = full_name

        st.query_params.clear()
        st.rerun()


def publish_to_linkedin(post_text: str) -> tuple[bool, str]:
    """Publish post (or sequential thread chunks) to LinkedIn REST Posts API."""
    access_token = st.session_state.get("li_access_token", "")
    sub_id = st.session_state.get("li_sub", "")

    if not access_token or not sub_id:
        return False, "Missing LinkedIn authentication credentials. Please reconnect."

    formatted_text = format_for_linkedin(post_text)
    chunks = split_into_linkedin_chunks(formatted_text, max_len=2950)

    headers = {
        "Authorization": f"Bearer {access_token}",
        "Linkedin-Version": "202604",
        "X-Restli-Protocol-Version": "2.0.0",
        "Content-Type": "application/json",
    }

    published_urns = []
    for idx, chunk in enumerate(chunks, start=1):
        payload = {
            "author": f"urn:li:person:{sub_id}",
            "commentary": chunk,
            "visibility": "PUBLIC",
            "distribution": {
                "feedDistribution": "MAIN_FEED",
                "targetEntities": [],
                "thirdPartyDistributionChannels": [],
            },
            "lifecycleState": "PUBLISHED",
            "isReshareDisabledByAuthor": False,
        }

        resp = requests.post(
            "https://api.linkedin.com/rest/posts",
            headers=headers,
            json=payload,
            timeout=25,
        )

        if resp.status_code not in (200, 201):
            return (
                False,
                f"Failed on part {idx}/{len(chunks)} — HTTP {resp.status_code}:\n{resp.text}",
            )

        post_id = resp.headers.get("x-restli-id", f"Part {idx}")
        published_urns.append(post_id)

    return True, f"Published {len(chunks)} post(s) successfully! IDs: {', '.join(published_urns)}"


# ==============================================================================
# 5. GROQ AI CONTENT GENERATION
# ==============================================================================
SYSTEM_PROMPT = """You are an elite LinkedIn SEO copywriter and inbound lead-generation strategist.
Write a high-converting LinkedIn post based on the user's topic.

Follow this exact structure:
1. HOOK: A punchy, curiosity-driven 2-line keyword-rich hook that stops the scroll (no generic intros).
2. INSIGHTS: Scannable, high-value practical insights using short paragraphs and concise bullet points (`- `). Emphasize key takeaways with **bold** text.
3. CTA: A low-friction, conversational call-to-action asking readers to comment a specific keyword or share their experience, or DM for details.
4. HASHTAGS: 3 to 5 relevant, high-traffic industry hashtags at the very bottom.

Keep the tone authoritative, authentic, and jargon-free. Do not include meta-commentary or conversational filler before or after the post."""


def generate_linkedin_post(topic: str) -> str:
    if not GROQ_API_KEY:
        raise RuntimeError("Server configuration missing GROQ_API_KEY.")

    client = Groq(api_key=GROQ_API_KEY)
    completion = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Write a LinkedIn post about: {topic}"},
        ],
        temperature=0.7,
        max_tokens=2048,
    )
    raw_output = completion.choices[0].message.content or ""
    return format_for_linkedin(raw_output)


# ==============================================================================
# 6. STREAMLIT UI & USER FLOW
# ==============================================================================
def main():
    # Initialize session state
    if "li_access_token" not in st.session_state:
        st.session_state["li_access_token"] = None
    if "li_sub" not in st.session_state:
        st.session_state["li_sub"] = None
    if "li_name" not in st.session_state:
        st.session_state["li_name"] = None
    if "draft_post" not in st.session_state:
        st.session_state["draft_post"] = ""

    # Process OAuth callback if ?code= is present
    handle_oauth_callback()

    # App Header
    st.title("💼 LinkedIn Post Agent")
    st.caption("Turn any topic into an SEO-optimized, ready-to-publish LinkedIn post.")

    # --------------------------------------------------------------------------
    # STEP 1: TOP CONNECTION BAR
    # --------------------------------------------------------------------------
    if not st.session_state["li_access_token"]:
        if not LINKEDIN_CLIENT_ID or not LINKEDIN_REDIRECT_URI:
            st.warning(
                "App configuration incomplete: LinkedIn OAuth credentials are not configured by the administrator."
            )
        else:
            auth_url = build_linkedin_auth_url()
            st.link_button(
                "🔗 Connect LinkedIn (Sign in with Google)",
                url=auth_url,
                use_container_width=True,
                type="primary",
            )
            st.caption(
                "Tip: You can choose **\"Sign in with Google\"** directly on LinkedIn's login screen."
            )
    else:
        col_status, col_disc = st.columns([4, 1])
        with col_status:
            st.success(f"✅ Connected to LinkedIn as **{st.session_state['li_name']}**")
        with col_disc:
            if st.button("Disconnect", use_container_width=True):
                st.session_state["li_access_token"] = None
                st.session_state["li_sub"] = None
                st.session_state["li_name"] = None
                st.rerun()

    st.divider()

    # --------------------------------------------------------------------------
    # STEP 2: TOPIC INPUT & GENERATION
    # --------------------------------------------------------------------------
    topic = st.text_input(
        "Enter your topic",
        placeholder="e.g., 5 AI automation workflows that save 10 hours a week for agency founders",
    )

    if st.button("✨ Generate LinkedIn Post", type="primary", use_container_width=True):
        if not topic.strip():
            st.warning("Please enter a topic first.")
        else:
            with st.spinner("Generating SEO-optimized LinkedIn post..."):
                try:
                    formatted_draft = generate_linkedin_post(topic.strip())
                    st.session_state["draft_post"] = formatted_draft
                except Exception as exc:
                    st.error(f"Generation Error: {exc}")

    # --------------------------------------------------------------------------
    # STEP 3: EDITABLE DRAFT, LIVE COUNTER & ONE-CLICK PUBLISHING
    # --------------------------------------------------------------------------
    if st.session_state["draft_post"]:
        st.subheader("Review & Edit Draft")

        edited_post = st.text_area(
            "Post Content (Unicode-formatted for LinkedIn)",
            value=st.session_state["draft_post"],
            height=320,
            key="post_editor",
        )
        st.session_state["draft_post"] = edited_post

        # Live character counter & chunk indicator
        char_count = len(edited_post)
        chunks_preview = split_into_linkedin_chunks(format_for_linkedin(edited_post))
        num_posts = len(chunks_preview)

        counter_col1, counter_col2 = st.columns(2)
        with counter_col1:
            st.caption(f"**Character Count:** {char_count:,} chars")
        with counter_col2:
            if num_posts == 1:
                st.caption("**Publishing Mode:** Single Post (< 3,000 limit)")
            else:
                st.caption(
                    f"**Publishing Mode:** Auto-split into **{num_posts} sequential posts** `(1/{num_posts})`"
                )

        if st.button("🚀 Publish to LinkedIn", type="primary", use_container_width=True):
            if not st.session_state["li_access_token"]:
                st.error("Please connect your LinkedIn account at the top before publishing.")
            elif not edited_post.strip():
                st.warning("Post content cannot be empty.")
            else:
                with st.spinner("Publishing to your LinkedIn feed..."):
                    success, message = publish_to_linkedin(edited_post)
                    if success:
                        st.success(message)
                        st.balloons()
                    else:
                        st.error(message)


if __name__ == "__main__":
    main()