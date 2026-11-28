import io
import json
import re
import time
from datetime import date, timedelta
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests
import streamlit as st
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

st.set_page_config(page_title="KairoTech Official DV360 PCR Agent", page_icon="🚀", layout="wide")

SCOPES = [
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/drive",
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/presentations",
    "https://www.googleapis.com/auth/display-video",
    "https://www.googleapis.com/auth/doubleclickbidmanager",
]

# Model names get retired often. Override without touching code by adding
# GEMINI_MODEL = "..." to your Streamlit secrets.
GEMINI_MODEL = st.secrets.get("GEMINI_MODEL", "gemini-3.8-flash")


# ---------------------------------------------------------------------------
# DIRECT OAUTH 2.0 LOGIN FLOW
# ---------------------------------------------------------------------------
def handle_google_login():
    if "google_creds" in st.session_state:
        return st.session_state["google_creds"]

    query_params = st.query_params
    if "code" in query_params:
        auth_code = query_params["code"]
        st.query_params.clear()
        token_resp = requests.post(
            "https://oauth2.googleapis.com/token",
            data={
                "code": auth_code,
                "client_id": st.secrets["GOOGLE_CLIENT_ID"],
                "client_secret": st.secrets["GOOGLE_CLIENT_SECRET"],
                "redirect_uri": st.secrets["REDIRECT_URI"],
                "grant_type": "authorization_code",
            },
            timeout=15,
        )
        token_data = token_resp.json()
        if "access_token" not in token_data:
            st.error(f"Login token error: {token_data.get('error_description', token_data)}")
            st.stop()

        creds = Credentials(
            token=token_data["access_token"],
            refresh_token=token_data.get("refresh_token"),
            token_uri="https://oauth2.googleapis.com/token",
            client_id=st.secrets["GOOGLE_CLIENT_ID"],
            client_secret=st.secrets["GOOGLE_CLIENT_SECRET"],
            scopes=SCOPES,
        )
        st.session_state["google_creds"] = creds
        st.rerun()

    params = {
        "client_id": st.secrets["GOOGLE_CLIENT_ID"],
        "redirect_uri": st.secrets["REDIRECT_URI"],
        "response_type": "code",
        "scope": " ".join(SCOPES),
        "access_type": "offline",
        "prompt": "consent",
    }
    auth_url = f"https://accounts.google.com/o/oauth2/v2/auth?{urlencode(params)}"
    st.title("🚀 KairoTech Official DV360 → PCR Deck Agent")
    st.info("Sign in with your official company Google account to access your DV360 campaigns, Google Sheets, and Master PCR Templates.")
    st.link_button("🔑 Sign in with Official Google Account", auth_url, type="primary")
    st.stop()


creds = handle_google_login()


def get_user_services():
    drive_svc = build("drive", "v3", credentials=creds, cache_discovery=False)
    sheets_svc = build("sheets", "v4", credentials=creds, cache_discovery=False)
    slides_svc = build("slides", "v1", credentials=creds, cache_discovery=False)
    dv360_svc = build("displayvideo", "v4", credentials=creds, cache_discovery=False)
    dbm_svc = build("doubleclickbidmanager", "v2", credentials=creds, cache_discovery=False)
    return drive_svc, sheets_svc, slides_svc, dv360_svc, dbm_svc


def get_gemini():
    return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


def extract_drive_id(url_or_id: str) -> str:
    for pattern in [r"/d/([a-zA-Z0-9-_]+)", r"/folders/([a-zA-Z0-9-_]+)", r"[?&]id=([a-zA-Z0-9-_]+)"]:
        m = re.search(pattern, url_or_id)
        if m:
            return m.group(1)
    return url_or_id.strip()


def http_error_message(err: HttpError) -> str:
    """Return a readable one-line message from a Google HttpError."""
    try:
        payload = json.loads(err.content.decode("utf-8", errors="ignore"))
        return payload.get("error", {}).get("message", str(err))
    except Exception:
        return str(err)


# ---------------------------------------------------------------------------
# LIVE DV360 DATA PULL (BID MANAGER API V2)
# ---------------------------------------------------------------------------
# IMPORTANT RULES OF THE BID MANAGER API (this is what caused your 400 error):
#   * Any "(Advertiser Currency)" metric such as METRIC_REVENUE_ADVERTISER or
#     METRIC_TOTAL_MEDIA_COST_ADVERTISER REQUIRES FILTER_ADVERTISER_CURRENCY
#     to be present in groupBys.  We therefore add it to EVERY report.
#   * FILTER_SITE does not exist.  Valid inventory dimensions are
#     FILTER_DOMAIN, FILTER_APP_URL, FILTER_SITE_ID.
#   * Some dimension + metric combinations are incompatible, so every report
#     tries a list of fallbacks instead of crashing the whole run.
CURRENCY_DIM = "FILTER_ADVERTISER_CURRENCY"

METRICS_FULL = [
    "METRIC_IMPRESSIONS",
    "METRIC_CLICKS",
    "METRIC_ACTIVE_VIEW_MEASURABLE_IMPRESSIONS",
    "METRIC_ACTIVE_VIEW_VIEWABLE_IMPRESSIONS",
    "METRIC_TOTAL_MEDIA_COST_ADVERTISER",
    "METRIC_REVENUE_ADVERTISER",
]
METRICS_NO_ACTIVE_VIEW = [
    "METRIC_IMPRESSIONS",
    "METRIC_CLICKS",
    "METRIC_TOTAL_MEDIA_COST_ADVERTISER",
    "METRIC_REVENUE_ADVERTISER",
]
METRICS_BASIC = ["METRIC_IMPRESSIONS", "METRIC_CLICKS"]

# Metric fallbacks tried in order for each dimension set.
METRIC_FALLBACKS = [METRICS_FULL, METRICS_NO_ACTIVE_VIEW, METRICS_BASIC]

NUMERIC_KEYWORDS = [
    "Impressions", "Clicks", "Viewable", "Measurable", "Revenue", "Cost",
    "Conversions", "Reach", "Fee", "Spend",
]


def _with_currency(group_bys):
    """Always include the advertiser currency dimension (fixes the 400 error)."""
    gb = list(group_bys)
    if CURRENCY_DIM not in gb:
        gb.append(CURRENCY_DIM)
    return gb


def _parse_dbm_csv(csv_text: str) -> pd.DataFrame:
    """Parse a Bid Manager CSV: skip any preamble, stop at the footer/summary block."""
    lines = csv_text.replace("\r\n", "\n").split("\n")
    header_idx = None
    for i, ln in enumerate(lines):
        if ln.strip() and ("Impressions" in ln or "Clicks" in ln):
            header_idx = i
            break
    if header_idx is None:
        header_idx = next((i for i, ln in enumerate(lines) if ln.strip()), None)
    if header_idx is None:
        return pd.DataFrame()

    body = [lines[header_idx]]
    for ln in lines[header_idx + 1:]:
        stripped = ln.strip()
        if not stripped or set(stripped) <= {","}:
            break  # blank row = end of data, the rest is the report footer
        body.append(ln)

    df = pd.read_csv(io.StringIO("\n".join(body)), on_bad_lines="skip")
    for col in df.columns:
        if any(k.lower() in col.lower() for k in NUMERIC_KEYWORDS):
            cleaned = df[col].astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False)
            cleaned = cleaned.replace({"-": np.nan, "--": np.nan, "nan": np.nan, "": np.nan})
            df[col] = pd.to_numeric(cleaned, errors="coerce").fillna(0)
    return df


def run_dbm_report(dbm_svc, advertiser_id, campaign_id, start_dt, end_dt, group_bys, metrics):
    query_body = {
        "metadata": {
            "title": f"PCR_Temp_{campaign_id}_{int(time.time())}",
            "dataRange": {
                "range": "CUSTOM_DATES",
                "customStartDate": {"year": start_dt.year, "month": start_dt.month, "day": start_dt.day},
                "customEndDate": {"year": end_dt.year, "month": end_dt.month, "day": end_dt.day},
            },
            "format": "CSV",
        },
        "params": {
            "type": "STANDARD",
            "groupBys": _with_currency(group_bys),
            "filters": [
                {"type": "FILTER_ADVERTISER", "value": str(advertiser_id)},
                {"type": "FILTER_MEDIA_PLAN", "value": str(campaign_id)},
            ],
            "metrics": metrics,
        },
        "schedule": {"frequency": "ONE_TIME"},
    }

    created = dbm_svc.queries().create(body=query_body).execute()
    qid = created["queryId"]
    try:
        run_resp = dbm_svc.queries().run(queryId=qid, synchronous=True).execute()
        rid = run_resp["key"]["reportId"]
        report_url = run_resp.get("metadata", {}).get("googleCloudStoragePath")
        state = run_resp.get("metadata", {}).get("status", {}).get("state")

        # Poll until DONE (also covers the case where synchronous returns early)
        waited = 0
        while not report_url or state not in (None, "DONE"):
            if state == "FAILED":
                raise RuntimeError("DV360 report generation FAILED.")
            if waited > 240:
                raise TimeoutError("DV360 report did not finish within 4 minutes.")
            time.sleep(3)
            waited += 3
            status = dbm_svc.queries().reports().get(queryId=qid, reportId=rid).execute()
            state = status.get("metadata", {}).get("status", {}).get("state")
            report_url = status.get("metadata", {}).get("googleCloudStoragePath")
            if state == "DONE" and report_url:
                break

        resp = requests.get(report_url, timeout=120)
        resp.raise_for_status()
        return _parse_dbm_csv(resp.text)
    finally:
        try:
            dbm_svc.queries().delete(queryId=qid).execute()
        except Exception:
            pass


def run_report_with_fallbacks(dbm_svc, adv_id, cmp_id, start_dt, end_dt, group_by_options, warnings, label):
    """
    Try each group-by option x each metric set until one is accepted by the API.
    Never raises for a 400 – instead records a warning and returns an empty frame,
    so one incompatible cut cannot kill the whole PCR build.
    """
    last_err = None
    for group_bys in group_by_options:
        for metrics in METRIC_FALLBACKS:
            try:
                df = run_dbm_report(dbm_svc, adv_id, cmp_id, start_dt, end_dt, group_bys, metrics)
                if group_bys is not group_by_options[0] or metrics is not METRIC_FALLBACKS[0]:
                    warnings.append(
                        f"{label}: used fallback dimensions {group_bys} with {len(metrics)} metrics."
                    )
                return df
            except HttpError as e:
                last_err = http_error_message(e)
                if e.resp.status in (401, 403):  # auth/permission problems won't be fixed by fallbacks
                    raise
                continue
    warnings.append(f"{label}: could not be pulled ({last_err}).")
    return pd.DataFrame()


def pull_all_campaign_reports(dbm_svc, adv_id, cmp_id, start_dt, end_dt):
    warnings = []
    cuts = {
        "daily_pacing": ("Daily pacing", [["FILTER_DATE", "FILTER_LINE_ITEM"], ["FILTER_DATE"]]),
        "creative_device": (
            "Creative & device",
            [
                ["FILTER_CREATIVE", "FILTER_CREATIVE_SIZE", "FILTER_DEVICE_TYPE"],
                ["FILTER_CREATIVE", "FILTER_DEVICE_TYPE"],
                ["FILTER_CREATIVE_SIZE", "FILTER_DEVICE_TYPE"],
            ],
        ),
        "audience_demo": (
            "Audience & demo",
            [
                ["FILTER_LINE_ITEM", "FILTER_AGE", "FILTER_GENDER"],
                ["FILTER_AGE", "FILTER_GENDER"],
                ["FILTER_LINE_ITEM", "FILTER_TARGETED_AGE", "FILTER_TARGETED_GENDER"],
                ["FILTER_LINE_ITEM"],
            ],
        ),
        # NOTE: FILTER_SITE is not a valid enum – use FILTER_DOMAIN / FILTER_APP_URL
        "top_domains": (
            "Top domains",
            [["FILTER_DOMAIN"], ["FILTER_APP_URL"], ["FILTER_SITE_ID"]],
        ),
    }
    reports = {}
    for key, (label, options) in cuts.items():
        reports[key] = run_report_with_fallbacks(dbm_svc, adv_id, cmp_id, start_dt, end_dt, options, warnings, label)
    return reports, warnings


# ---------------------------------------------------------------------------
# KPI HELPERS
# ---------------------------------------------------------------------------
def find_col(df, *keywords):
    for c in df.columns:
        if all(k.lower() in c.lower() for k in keywords):
            return c
    return None


def compute_kpis(reports):
    df = reports.get("daily_pacing")
    if df is None or df.empty:
        df = next((d for d in reports.values() if d is not None and not d.empty), pd.DataFrame())
    if df.empty:
        return {}

    def total(*kw):
        c = find_col(df, *kw)
        return float(df[c].sum()) if c else 0.0

    imps = total("Impressions") if find_col(df, "Impressions") else 0.0
    # "Impressions" can also match "Active View: Viewable Impressions" – prefer exact name
    exact = next((c for c in df.columns if c.strip().lower() == "impressions"), None)
    if exact:
        imps = float(df[exact].sum())
    clicks = float(df[next((c for c in df.columns if c.strip().lower() == "clicks"), df.columns[0])].sum()) \
        if any(c.strip().lower() == "clicks" for c in df.columns) else 0.0
    viewable = total("Viewable", "Impressions")
    measurable = total("Measurable", "Impressions")
    spend = total("Total Media Cost") or total("Revenue")
    currency_col = find_col(df, "Currency")
    currency = str(df[currency_col].iloc[0]) if currency_col and len(df) else ""

    return {
        "impressions": imps,
        "clicks": clicks,
        "ctr": (clicks / imps * 100) if imps else 0.0,
        "viewability": (viewable / measurable * 100) if measurable else 0.0,
        "spend": spend,
        "ecpm": (spend / imps * 1000) if imps else 0.0,
        "currency": currency,
    }


# ---------------------------------------------------------------------------
# AI INSIGHT SYNTHESIZER
# ---------------------------------------------------------------------------
def _safe_json(text: str):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    return json.loads(text)


STORY_KEYS = [
    "exec_summary_narrative", "audience_narrative", "creative_narrative",
    "site_narrative", "device_narrative",
]


def generate_ai_pcr_story(campaign_name, start_dt, end_dt, reports, kpis, media_plan_file=None):
    mp_context = "No external Media Plan uploaded; use DV360 actual spend and delivery metrics."
    if media_plan_file is not None:
        try:
            xls = pd.ExcelFile(media_plan_file)
            mp_context = pd.read_excel(xls, sheet_name=xls.sheet_names[-1]).dropna(how="all").head(35).to_string()
        except Exception as e:
            mp_context = f"Media plan could not be read ({e}); use DV360 actuals."

    summaries = {
        k: v.head(25).fillna(0).to_dict(orient="records")
        for k, v in reports.items()
        if v is not None and not v.empty
    }

    client = get_gemini()
    prompt = f"""
You are a Senior Programmatic Media Strategist at KairoTech building a Post-Campaign Report (PCR) for:
Campaign: {campaign_name} | Flight: {start_dt} to {end_dt}
Overall KPIs: {json.dumps(kpis, default=str)}
Media Plan Context:
{mp_context}
Live DV360 Multi-Report Data:
{json.dumps(summaries, default=str)}
Analyze the multi-report DV360 data and return strictly valid JSON with keys:
- exec_summary_narrative (string, 2-3 crisp sentences with exact numbers)
- audience_narrative (string, 2 sentences highlighting winning cohort/demographic)
- creative_narrative (string, 2 sentences highlighting top volume vs top CTR format)
- site_narrative (string, 2 sentences highlighting top domains & quality)
- device_narrative (string, 2 sentences highlighting device share & engagement)
- key_takeaways (list of 3 strings: Media Performance, Audience Insight, Campaign Effectiveness)
- scale_recommendations (list of 3 strings: Scale Audience, Optimize Creative/Inventory, Next-Flight Readiness)
If a report is missing or empty, say that data was not available for that cut instead of inventing numbers.
"""
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    story = _safe_json(resp.text)
    if isinstance(story, list) and story:
        story = story[0]
    for k in STORY_KEYS:
        story.setdefault(k, "Not available.")
    for k in ("key_takeaways", "scale_recommendations"):
        v = story.get(k, [])
        story[k] = v if isinstance(v, list) else [str(v)]
        story[k] = (story[k] + ["Not available."] * 3)[:3]
    return story


# ---------------------------------------------------------------------------
# SLIDES: fill {{TAGS}} in the Master template
# ---------------------------------------------------------------------------
def build_replacements(cmp_label, start_dt, end_dt, kpis, story, date_placeholder):
    flight = f"{start_dt.strftime('%B %d')} to {end_dt.strftime('%B %d, %Y')}"
    cur = kpis.get("currency", "")
    rep = {
        "{{CAMPAIGN_NAME}}": cmp_label,
        "{{FLIGHT_DATES}}": flight,
        "{{IMPRESSIONS}}": f"{kpis.get('impressions', 0):,.0f}",
        "{{CLICKS}}": f"{kpis.get('clicks', 0):,.0f}",
        "{{CTR}}": f"{kpis.get('ctr', 0):.2f}%",
        "{{VIEWABILITY}}": f"{kpis.get('viewability', 0):.1f}%",
        "{{SPEND}}": f"{cur} {kpis.get('spend', 0):,.2f}".strip(),
        "{{ECPM}}": f"{cur} {kpis.get('ecpm', 0):,.2f}".strip(),
        "{{EXEC_SUMMARY}}": story["exec_summary_narrative"],
        "{{AUDIENCE_NARRATIVE}}": story["audience_narrative"],
        "{{CREATIVE_NARRATIVE}}": story["creative_narrative"],
        "{{SITE_NARRATIVE}}": story["site_narrative"],
        "{{DEVICE_NARRATIVE}}": story["device_narrative"],
    }
    for i, t in enumerate(story["key_takeaways"], start=1):
        rep[f"{{{{TAKEAWAY_{i}}}}}"] = t
    for i, t in enumerate(story["scale_recommendations"], start=1):
        rep[f"{{{{RECOMMENDATION_{i}}}}}"] = t
    if date_placeholder.strip():
        rep[date_placeholder.strip()] = flight
    return rep


def apply_replacements(slides_svc, pres_id, replacements):
    reqs = [
        {"replaceAllText": {"containsText": {"text": k, "matchCase": True}, "replaceText": str(v)}}
        for k, v in replacements.items()
    ]
    resp = slides_svc.presentations().batchUpdate(presentationId=pres_id, body={"requests": reqs}).execute()
    changed = {}
    for (k, _), r in zip(replacements.items(), resp.get("replies", [])):
        changed[k] = r.get("replaceAllText", {}).get("occurrencesChanged", 0)
    return changed


# ---------------------------------------------------------------------------
# CHAT-BASED SLIDE FIXER
# ---------------------------------------------------------------------------
def apply_chat_edit_to_slides(slides_svc, pres_id, user_instruction):
    pres = slides_svc.presentations().get(presentationId=pres_id).execute()
    slide_summaries = []
    for idx, s in enumerate(pres.get("slides", []), start=1):
        texts = []
        for el in s.get("pageElements", []):
            el_id = el.get("objectId")
            if "shape" in el and "text" in el["shape"]:
                t = "".join(
                    tr.get("textRun", {}).get("content", "")
                    for tr in el["shape"]["text"].get("textElements", [])
                ).strip()
                if t:
                    texts.append({"objectId": el_id, "text": t[:200]})
            elif "table" in el:
                texts.append({"objectId": el_id, "type": "table", "rows": len(el["table"].get("tableRows", []))})
        slide_summaries.append({"slide_number": idx, "pageObjectId": s["objectId"], "elements": texts})

    client = get_gemini()
    prompt = f"""
You are a Google Slides API assistant. Generate valid Google Slides API `batchUpdate` requests to fulfill the user's edit request.
Presentation Structure: {json.dumps(slide_summaries)}
User Request: "{user_instruction}"
Return strictly valid JSON with keys:
1. "summary": Short confirmation of what was changed.
2. "requests": List of valid Google Slides API batchUpdate request objects.
"""
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    plan = _safe_json(resp.text)
    if isinstance(plan, list):
        plan = {"summary": "Updated presentation.", "requests": plan}
    reqs = plan.get("requests") or []
    if reqs:
        try:
            slides_svc.presentations().batchUpdate(presentationId=pres_id, body={"requests": reqs}).execute()
        except HttpError as e:
            return f"Slides rejected the generated edit: {http_error_message(e)}. Try rephrasing your instruction."
    return plan.get("summary", "Updated presentation.")


# ---------------------------------------------------------------------------
# MAIN TEAM WORKSPACE UI
# ---------------------------------------------------------------------------
drive_svc, sheets_svc, slides_svc, dv360_svc, dbm_svc = get_user_services()

st.title("🚀 KairoTech Official DV360 → PCR Deck Agent")

with st.sidebar:
    st.header("1. Select DV360 Campaign")
    adv_id = st.text_input("DV360 Advertiser ID", value=st.secrets.get("DV360_ADVERTISER_ID", ""))
    manual_cmp_id = st.text_input("DV360 Campaign ID (Optional — enter directly or pick below)")

    cmp_id, cmp_label = None, ""
    if adv_id:
        try:
            adv_info = dv360_svc.advertisers().get(advertiserId=adv_id.strip()).execute()
            st.caption(f"Connected Advertiser: **{adv_info.get('displayName', adv_id)}**")

            if manual_cmp_id.strip():
                cmp_info = dv360_svc.advertisers().campaigns().get(
                    advertiserId=adv_id.strip(), campaignId=manual_cmp_id.strip()
                ).execute()
                cmp_id = cmp_info["campaignId"]
                cmp_label = f"{cmp_info['displayName']} ({cmp_id})"
                st.success(f"Selected Campaign: **{cmp_label}**")
            else:
                campaigns, token = [], None
                for _ in range(5):  # up to 1000 campaigns
                    resp = dv360_svc.advertisers().campaigns().list(
                        advertiserId=adv_id.strip(), pageSize=200, pageToken=token
                    ).execute()
                    campaigns += resp.get("campaigns", [])
                    token = resp.get("nextPageToken")
                    if not token:
                        break
                cmp_map = {f"{c['displayName']} ({c['campaignId']})": c["campaignId"] for c in campaigns}
                if cmp_map:
                    cmp_label = st.selectbox("Or Select Campaign from List", options=list(cmp_map.keys()))
                    cmp_id = cmp_map.get(cmp_label)
                else:
                    st.warning("No campaigns found under this Advertiser ID.")
        except HttpError as e:
            st.error(f"DV360 Lookup Error: {http_error_message(e)}")
        except Exception as e:
            st.error(f"DV360 Lookup Error: {e}")

    c_d1, c_d2 = st.columns(2)
    start_dt = c_d1.date_input("Start Date", value=date.today() - timedelta(days=30))
    end_dt = c_d2.date_input("End Date", value=date.today() - timedelta(days=1))

    st.header("2. PCR Template & Output")
    template_url = st.text_input("Master PCR Slides Template URL")
    folder_url = st.text_input("Output Google Drive Folder URL")
    date_placeholder = st.text_input("Date text in template to replace", value="October 27 to Nov 11")
    media_plan_file = st.file_uploader("Optional: Media Plan (.xlsx)", type=["xlsx", "xls"])

    run_btn = st.button("✨ Pull DV360 & Build PCR Deck", type="primary", use_container_width=True)
    if st.button("Log Out"):
        del st.session_state["google_creds"]
        st.rerun()

if run_btn:
    if not (adv_id and cmp_id and template_url and folder_url):
        st.error("Please enter an Advertiser ID, select or enter a Campaign ID, and provide both the Template URL and Output Drive Folder URL.")
    elif start_dt > end_dt:
        st.error("Start Date must be on or before End Date.")
    else:
        try:
            with st.status("Pulling Live DV360 Reports & Building Presentation...", expanded=True) as status:
                st.write("📊 Querying DV360 Bid Manager API (Pacing, Creative, Audience, Domains)...")
                reports, warnings = pull_all_campaign_reports(dbm_svc, adv_id.strip(), cmp_id, start_dt, end_dt)

                if all(df is None or df.empty for df in reports.values()):
                    status.update(label="No data returned from DV360", state="error")
                    st.error("DV360 returned no rows for this campaign and date range. Check the dates and that the campaign delivered.")
                    for w in warnings:
                        st.warning(w)
                    st.stop()

                kpis = compute_kpis(reports)

                st.write("🧠 Gemini AI synthesizing cross-report insights...")
                ai_story = generate_ai_pcr_story(cmp_label, start_dt, end_dt, reports, kpis, media_plan_file)

                st.write("📑 Copying Master Slide Template into your Drive folder...")
                template_id = extract_drive_id(template_url)
                folder_id = extract_drive_id(folder_url)
                copied = drive_svc.files().copy(
                    fileId=template_id,
                    body={"name": f"{cmp_label} - PCR Deck", "parents": [folder_id]},
                    fields="id, webViewLink",
                    supportsAllDrives=True,
                ).execute()
                pres_id = copied["id"]

                st.write("✍️ Filling the deck...")
                replacements = build_replacements(cmp_label, start_dt, end_dt, kpis, ai_story, date_placeholder)
                changed = apply_replacements(slides_svc, pres_id, replacements)
                unused = [k for k, n in changed.items() if n == 0]

                st.session_state.update(
                    pres_id=pres_id,
                    pres_link=copied["webViewLink"],
                    reports=reports,
                    ai_story=ai_story,
                    kpis=kpis,
                    warnings=warnings,
                    unused_tags=unused,
                    chat_history=[],
                )
                status.update(label="✅ Live DV360 Data Pulled & PCR Deck Created!", state="complete")
        except HttpError as err:
            st.error(f"Google API Error ({err.resp.status}): {http_error_message(err)}")
        except Exception as exc:
            st.error(f"Unexpected Error: {exc}")

if "ai_story" in st.session_state:
    col1, col2 = st.columns([1.1, 0.9], gap="large")

    with col1:
        for w in st.session_state.get("warnings", []):
            st.warning(w)

        k = st.session_state.get("kpis", {})
        if k:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Impressions", f"{k['impressions']:,.0f}")
            m2.metric("Clicks", f"{k['clicks']:,.0f}")
            m3.metric("CTR", f"{k['ctr']:.2f}%")
            m4.metric(f"Spend {k['currency']}".strip(), f"{k['spend']:,.0f}")

        st.subheader("🧠 AI-Discovered Campaign Insights")
        story = st.session_state["ai_story"]
        st.info(f"**Executive Summary:**\n\n{story['exec_summary_narrative']}")
        st.success(f"**Audience Insight:**\n\n{story['audience_narrative']}")
        st.info(f"**Creative Insight:**\n\n{story['creative_narrative']}")
        st.success(f"**Site Insight:**\n\n{story['site_narrative']}")
        st.info(f"**Device Insight:**\n\n{story['device_narrative']}")

        with st.expander("View Raw DV360 Report Cuts"):
            tabs = st.tabs(["Daily Pacing", "Creative & Device", "Audience & Demo", "Top Domains"])
            for tab, key in zip(tabs, ["daily_pacing", "creative_device", "audience_demo", "top_domains"]):
                with tab:
                    st.dataframe(st.session_state["reports"][key], use_container_width=True)

    with col2:
        st.subheader("📑 Slide Deck & Live Chat Editor")
        st.markdown(f"✅ **[Open Generated Google Slides Deck]({st.session_state['pres_link']})**")
        if st.session_state.get("unused_tags"):
            with st.expander("Template tags not found in your deck"):
                st.caption("These placeholders were not present in the template, so nothing was replaced for them:")
                st.code("\n".join(st.session_state["unused_tags"]))
        st.divider()

        for msg in st.session_state.get("chat_history", []):
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

        user_msg = st.chat_input("Ask the agent to update text, alignment, or metrics on any slide...")
        if user_msg:
            st.session_state["chat_history"].append({"role": "user", "content": user_msg})
            with st.chat_message("user"):
                st.write(user_msg)
            with st.spinner("Updating Google Slides..."):
                try:
                    reply = apply_chat_edit_to_slides(slides_svc, st.session_state["pres_id"], user_msg)
                except Exception as e:
                    reply = f"Could not apply that edit: {e}"
            st.session_state["chat_history"].append({"role": "assistant", "content": reply})
            with st.chat_message("assistant"):
                st.write(reply)

# === END OF APP.PY ===
