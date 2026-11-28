import streamlit as st
import pandas as pd
import numpy as np
import json
import re
import time
import io
import requests
from urllib.parse import urlencode
from datetime import date, timedelta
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

# --- DIRECT OAUTH 2.0 LOGIN FLOW ---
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
    st.link_button("🔐 Sign in with Official Google Account", auth_url, type="primary")
    st.stop()

creds = handle_google_login()

def get_user_services():
    drive_svc = build("drive", "v3", credentials=creds)
    sheets_svc = build("sheets", "v4", credentials=creds)
    slides_svc = build("slides", "v1", credentials=creds)
    dv360_svc = build("displayvideo", "v4", credentials=creds)
    dbm_svc = build("doubleclickbidmanager", "v2", credentials=creds)
    return drive_svc, sheets_svc, slides_svc, dv360_svc, dbm_svc

def get_gemini():
    return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

def extract_drive_id(url_or_id: str) -> str:
    for pattern in [r"/d/([a-zA-Z0-9-_]+)", r"/folders/([a-zA-Z0-9-_]+)"]:
        m = re.search(pattern, url_or_id)
        if m:
            return m.group(1)
    return url_or_id.strip()

# --- LIVE DV360 DATA PULL (BID MANAGER V2 VALID ENUMS) ---
def run_dbm_report(dbm_svc, advertiser_id, campaign_id, start_dt, end_dt, group_bys, metrics):
    safe_group_bys = list(dict.fromkeys(list(group_bys) + ["FILTER_ADVERTISER_CURRENCY"]))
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
            "groupBys": safe_group_bys,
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
        report_url = run_resp.get("metadata", {}).get("googleCloudStoragePath")
        if not report_url:
            rid = run_resp["key"]["reportId"]
            for _ in range(30):
                status = dbm_svc.queries().reports().get(queryId=qid, reportId=rid).execute()
                if status["metadata"]["status"]["state"] == "DONE":
                    report_url = status["metadata"]["googleCloudStoragePath"]
                    break
                time.sleep(2)

        csv_text = requests.get(report_url).text
        lines = [ln for ln in csv_text.splitlines() if ln and not ln.startswith((",", "Report ", "Date Range", "Group By", "Filter "))]
        df = pd.read_csv(io.StringIO("\n".join(lines)))
        for col in df.columns:
            if any(k in col for k in ["Impressions", "Clicks", "Viewable", "Revenue", "Conversions", "Reach"]):
                df[col] = pd.to_numeric(df[col].replace("-", np.nan), errors="coerce").fillna(0)
        return df
    finally:
        try:
            dbm_svc.queries().delete(queryId=qid).execute()
        except Exception:
            pass

def pull_all_campaign_reports(dbm_svc, adv_id, cmp_id, start_dt, end_dt):
    base_metrics = [
        "METRIC_IMPRESSIONS",
        "METRIC_CLICKS",
        "METRIC_ACTIVE_VIEW_VIEWABLE_IMPRESSIONS",
        "METRIC_REVENUE_ADVERTISER",
    ]
    return {
        "daily_pacing": run_dbm_report(dbm_svc, adv_id, cmp_id, start_dt, end_dt, ["FILTER_DATE", "FILTER_LINE_ITEM"], base_metrics),
        "creative_device": run_dbm_report(dbm_svc, adv_id, cmp_id, start_dt, end_dt, ["FILTER_CREATIVE", "FILTER_CREATIVE_SIZE", "FILTER_DEVICE_TYPE"], base_metrics),
        "audience_demo": run_dbm_report(dbm_svc, adv_id, cmp_id, start_dt, end_dt, ["FILTER_LINE_ITEM", "FILTER_AGE", "FILTER_GENDER"], base_metrics),
        "top_domains": run_dbm_report(dbm_svc, adv_id, cmp_id, start_dt, end_dt, ["FILTER_SITE_ID"], base_metrics),
    }

# --- AI INSIGHT SYNTHESIZER ---
def generate_ai_pcr_story(campaign_name, start_dt, end_dt, reports, media_plan_file=None):
    mp_context = "No external Media Plan uploaded; use DV360 actual spend and delivery metrics."
    if media_plan_file is not None:
        xls = pd.ExcelFile(media_plan_file)
        mp_context = pd.read_excel(xls, sheet_name=xls.sheet_names[-1]).dropna(how="all").head(35).to_string()

    summaries = {k: v.head(25).to_dict(orient="records") for k, v in reports.items() if not v.empty}
    client = get_gemini()
    prompt = f"""
    You are a Senior Programmatic Media Strategist at KairoTech building a Post-Campaign Report (PCR) for:
    Campaign: {campaign_name} | Flight: {start_dt} to {end_dt}

    Media Plan Context:
    {mp_context}

    Live DV360 Multi-Report Data:
    {json.dumps(summaries)}

    Analyze the multi-report DV360 data and return strictly valid JSON with keys:
    - exec_summary_narrative (string, 2-3 crisp sentences with exact numbers)
    - audience_narrative (string, 2 sentences highlighting winning cohort/demographic)
    - creative_narrative (string, 2 sentences highlighting top volume vs top CTR format)
    - site_narrative (string, 2 sentences highlighting top domains & quality)
    - device_narrative (string, 2 sentences highlighting device share & engagement)
    - key_takeaways (list of 3 strings: Media Performance, Audience Insight, Campaign Effectiveness)
    - scale_recommendations (list of 3 strings: Scale Audience, Optimize Creative/Inventory, Next-Flight Readiness)
    """
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(resp.text)

# --- CHAT-BASED SLIDE FIXER ---
def apply_chat_edit_to_slides(slides_svc, pres_id, user_instruction):
    pres = slides_svc.presentations().get(presentationId=pres_id).execute()
    slide_summaries = []
    for idx, s in enumerate(pres.get("slides", []), start=1):
        texts = []
        for el in s.get("pageElements", []):
            el_id = el.get("objectId")
            if "shape" in el and "text" in el["shape"]:
                t = "".join(tr.get("textRun", {}).get("content", "") for tr in el["shape"]["text"].get("textElements", [])).strip()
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
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    plan = json.loads(resp.text)
    if plan.get("requests"):
        slides_svc.presentations().batchUpdate(presentationId=pres_id, body={"requests": plan["requests"]}).execute()
    return plan.get("summary", "Updated presentation.")

# --- MAIN TEAM WORKSPACE UI ---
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
                    advertiserId=adv_id.strip(),
                    campaignId=manual_cmp_id.strip()
                ).execute()
                cmp_id = cmp_info["campaignId"]
                cmp_label = f"{cmp_info['displayName']} ({cmp_id})"
                st.success(f"Selected Campaign: **{cmp_label}**")
            else:
                cmp_resp = dv360_svc.advertisers().campaigns().list(advertiserId=adv_id.strip(), pageSize=200).execute()
                cmp_map = {f"{c['displayName']} ({c['campaignId']})": c["campaignId"] for c in cmp_resp.get("campaigns", [])}
                if cmp_map:
                    cmp_label = st.selectbox("Or Select Campaign from List", options=list(cmp_map.keys()))
                    cmp_id = cmp_map.get(cmp_label)
                else:
                    st.warning("No campaigns found under this Advertiser ID.")
        except Exception as e:
            st.error(f"DV360 Lookup Error: {e}")

    c_d1, c_d2 = st.columns(2)
    start_dt = c_d1.date_input("Start Date", value=date.today() - timedelta(days=30))
    end_dt = c_d2.date_input("End Date", value=date.today())

    st.header("2. PCR Template & Output")
    template_url = st.text_input("Master PCR Slides Template URL")
    folder_url = st.text_input("Output Google Drive Folder URL")
    media_plan_file = st.file_uploader("Optional: Media Plan (.xlsx)", type=["xlsx", "xls"])

    run_btn = st.button("✨ Pull DV360 & Build PCR Deck", type="primary", use_container_width=True)
    if st.button("Log Out"):
        del st.session_state["google_creds"]
        st.rerun()

if run_btn:
    if not (adv_id and cmp_id and template_url and folder_url):
        st.error("Please enter an Advertiser ID, select or enter a Campaign ID, and provide both the Template URL and Output Drive Folder URL.")
    else:
        try:
            with st.status("Pulling Live DV360 Reports & Building Presentation...", expanded=True) as status:
                st.write("📡 Querying DV360 Bid Manager API (Pacing, Creative, Audience, Domains)...")
                reports = pull_all_campaign_reports(dbm_svc, adv_id.strip(), cmp_id, start_dt, end_dt)

                st.write("🧠 Gemini AI synthesizing cross-report insights...")
                ai_story = generate_ai_pcr_story(cmp_label, start_dt, end_dt, reports, media_plan_file)

                st.write("📑 Copying Master Slide Template into your Drive folder...")
                template_id = extract_drive_id(template_url)
                folder_id = extract_drive_id(folder_url)
                copied = drive_svc.files().copy(
                    fileId=template_id,
                    body={"name": f"{cmp_label} - PCR Deck", "parents": [folder_id]},
                    fields="id, webViewLink",
                ).execute()

                pres_id = copied["id"]
                replacements = {
                    "October 27 to Nov 11": f"{start_dt.strftime('%B %d')} to {end_dt.strftime('%B %d, %Y')}",
                }
                reqs = [{"replaceAllText": {"containsText": {"text": k}, "replaceText": v}} for k, v in replacements.items()]
                if reqs:
                    slides_svc.presentations().batchUpdate(presentationId=pres_id, body={"requests": reqs}).execute()

                st.session_state["pres_id"] = pres_id
                st.session_state["pres_link"] = copied["webViewLink"]
                st.session_state["reports"] = reports
                st.session_state["ai_story"] = ai_story
                st.session_state["chat_history"] = []
                status.update(label="✅ Live DV360 Data Pulled & PCR Deck Created!", state="complete")
        except HttpError as err:
            st.error(f"Google API Error ({err.resp.status}): {err.content.decode('utf-8', errors='ignore')}")
        except Exception as exc:
            st.error(f"Unexpected Error: {exc}")

if "ai_story" in st.session_state:
    col1, col2 = st.columns([1.1, 0.9], gap="large")
    with col1:
        st.subheader("🧠 AI-Discovered Campaign Insights")
        story = st.session_state["ai_story"]
        st.info(f"**Executive Summary:**\n\n{story['exec_summary_narrative']}")
        st.success(f"**Audience Insight:**\n\n{story['audience_narrative']}")
        st.info(f"**Creative Insight:**\n\n{story['creative_narrative']}")
        with st.expander("View Raw DV360 Report Cuts"):
            tabs = st.tabs(["Daily Pacing", "Creative & Device", "Audience & Demo", "Top Domains"])
            for tab, key in zip(tabs, ["daily_pacing", "creative_device", "audience_demo", "top_domains"]):
                with tab:
                    st.dataframe(st.session_state["reports"][key], use_container_width=True)

    with col2:
        st.subheader("💬 Slide Deck & Live Chat Editor")
        st.markdown(f"✅ **[Open Generated Google Slides Deck]({st.session_state['pres_link']})**")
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
                reply = apply_chat_edit_to_slides(slides_svc, st.session_state["pres_id"], user_msg)
                st.session_state["chat_history"].append({"role": "assistant", "content": reply})
                with st.chat_message("assistant"):
                    st.write(reply)
# === END OF APP.PY ===
