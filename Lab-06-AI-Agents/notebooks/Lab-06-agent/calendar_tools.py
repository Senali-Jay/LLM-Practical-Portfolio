"""
PUSL 3205 - Lab 6, Part D: Google Calendar tools for the agent

Tools:
  check_today_schedule   - list today's events
  create_calendar_event  - add an event (asks YOU to approve it in the terminal first)

One-time setup (see the guide): enable the Google Calendar API, create a Desktop-app
OAuth client, download it as credentials.json into this folder.

Install:  pip install google-api-python-client google-auth-httplib2 google-auth-oauthlib
First run (opens the browser to sign in, creates token.json):  python calendar_tools.py
"""
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from langchain_core.tools import tool

SCOPES = ["https://www.googleapis.com/auth/calendar"]
TZ_NAME = "Asia/Colombo"
TZ = ZoneInfo(TZ_NAME)
BASE_DIR = Path(__file__).resolve().parent
CREDENTIALS_FILE = BASE_DIR / "credentials.json"   # downloaded from Google Cloud
TOKEN_FILE = BASE_DIR / "token.json"               # created automatically after sign-in
REQUIRE_APPROVAL = True                            # ask before creating an event

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


# ------------------------------------------------------------ Google auth
def get_service():
    try:
        from google.auth.exceptions import RefreshError
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
    except ImportError as e:
        raise RuntimeError(
            "Missing Google libraries. Run: pip install google-api-python-client "
            "google-auth-httplib2 google-auth-oauthlib"
        ) from e

    creds = None
    if TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)
    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except RefreshError:
            creds = None  # tokens of apps in "Testing" mode expire after 7 days -> sign in again
    if not creds or not creds.valid:
        if not CREDENTIALS_FILE.exists():
            raise RuntimeError(f"credentials.json not found in {BASE_DIR}")
        flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_FILE), SCOPES)
        creds = flow.run_local_server(port=0)
    TOKEN_FILE.write_text(creds.to_json())
    return build("calendar", "v3", credentials=creds)


# --------------------------------------------------------------- parsing
def parse_date(text: str):
    """'today', 'tomorrow', 'friday', 'next monday' or YYYY-MM-DD -> date."""
    t = text.strip().lower().removeprefix("next ")
    today = datetime.now(TZ).date()
    if t in ("", "today", "now"):
        return today
    if t == "tomorrow":
        return today + timedelta(days=1)
    if t in WEEKDAYS:
        return today + timedelta(days=(WEEKDAYS.index(t) - today.weekday()) % 7 or 7)
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(t, fmt).date()
        except ValueError:
            pass
    raise ValueError(f"Could not understand the date '{text}'. Use today, tomorrow or YYYY-MM-DD.")


def parse_time(text: str):
    """'10:00', '14:30', '10am', '2:30 pm' -> time."""
    t = text.strip().lower().replace(" ", "").replace(".", "")
    for fmt in ("%H:%M", "%I:%M%p", "%I%p", "%H"):
        try:
            return datetime.strptime(t, fmt).time()
        except ValueError:
            pass
    raise ValueError(f"Could not understand the time '{text}'. Use HH:MM (24h) or like 2pm.")


# ------------------------------------------------------------------ tools
@tool
def check_today_schedule() -> str:
    """Check today's schedule: list all events on the user's Google Calendar for today.
    Use it when the user asks what is on their calendar or schedule today."""
    try:
        service = get_service()
        start = datetime.now(TZ).replace(hour=0, minute=0, second=0, microsecond=0)
        end = start + timedelta(days=1)
        items = (
            service.events()
            .list(calendarId="primary", timeMin=start.isoformat(), timeMax=end.isoformat(),
                  singleEvents=True, orderBy="startTime")
            .execute()
            .get("items", [])
        )
    except Exception as e:
        return f"Calendar error: {e}"

    if not items:
        return f"No events on {start:%A, %d %B %Y}. The day is free."
    lines = [f"Schedule for {start:%A, %d %B %Y}:"]
    for ev in items:
        s, e = ev["start"], ev["end"]
        if "dateTime" in s:
            when = (f"{datetime.fromisoformat(s['dateTime']).astimezone(TZ):%H:%M}-"
                    f"{datetime.fromisoformat(e['dateTime']).astimezone(TZ):%H:%M}")
        else:
            when = "All day"
        lines.append(f"- {when}  {ev.get('summary', '(no title)')}")
    return "\n".join(lines)


@tool
def create_calendar_event(title: str, date: str, start_time: str, end_time: str = "") -> str:
    """Create a new event on the user's Google Calendar.
    title: event name, e.g. 'Study session'.
    date: 'today', 'tomorrow' or YYYY-MM-DD.
    start_time: like '10:00' or '2pm'.
    end_time: optional, same format; defaults to one hour after the start."""
    try:
        day = parse_date(date)
        start = datetime.combine(day, parse_time(start_time), tzinfo=TZ)
        end = datetime.combine(day, parse_time(end_time), tzinfo=TZ) if end_time.strip() else start + timedelta(hours=1)
        if end <= start:
            return "Tool error: the end time must be after the start time."
    except ValueError as e:
        return f"Tool error: {e}"

    if REQUIRE_APPROVAL:
        print(f"\n[APPROVAL NEEDED] Create '{title}' on {day:%A, %d %B %Y}, {start:%H:%M}-{end:%H:%M}?")
        if input("Approve? (y/n): ").strip().lower() not in ("y", "yes"):
            return "Event creation was cancelled by the user. Nothing was created."

    try:
        body = {
            "summary": title,
            "start": {"dateTime": start.isoformat(), "timeZone": TZ_NAME},
            "end": {"dateTime": end.isoformat(), "timeZone": TZ_NAME},
        }
        created = get_service().events().insert(calendarId="primary", body=body).execute()
    except Exception as e:
        return f"Calendar error: {e}"
    return (f"Event created: '{title}' on {day:%A, %d %B %Y} from {start:%H:%M} to {end:%H:%M}. "
            f"Link: {created.get('htmlLink', 'n/a')}")


if __name__ == "__main__":
    # First run opens the browser so you can sign in and approve access.
    print(check_today_schedule.invoke({}))
