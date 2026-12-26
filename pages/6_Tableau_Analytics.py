
from pathlib import Path
import re

import pandas as pd
import streamlit as st

from src.dashboard.database import (
    check_database,
    load_traces,
)

st.set_page_config(
    page_title="Tableau Analytics | AI-INSIGHT-360",
    page_icon="📊",
    layout="wide",
)

ROOT = Path(__file__).resolve().parents[1]

# Page styling

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
}
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E1E4E0;
    padding: 16px;
    border-radius: 8px;
}
[data-testid="stMetricValue"] {
    color: #42658B;
}
</style>
""", unsafe_allow_html=True)

st.title("Tableau Analytics")

st.caption(
    "Reporting | Visual analytics "
    "| AI monitoring"
)

# Database connectivity

connected = check_database()

if connected:
    st.sidebar.success("PostgreSQL Connected")
else:
    st.sidebar.warning("PostgreSQL Unavailable")


# Professional dashboard titles

def dashboard_title(path):

    title = (
        path.stem
        .replace("_", " ")
        .replace("-", " ")
        .title()
    )

    replacements = {
        "Ai": "AI",
        "Sla": "SLA",
        "Kpi": "KPI",
        "Llm": "LLM",
        "Rag": "RAG",
        "Api": "API",
        "Ml": "ML",
        "EtL": "ETL",
        "Etl": "ETL",
    }

    for old, new in replacements.items():

        title = re.sub(
            rf"\b{old}\b",
            new,
            title,
        )

    return title


# Exclude unrelated screenshots

def is_dashboard_image(path):

    if not path.is_file():
        return False

    if path.suffix.lower() not in [
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
    ]:
        return False

    name = path.stem.lower()

    # Exclude automatically generated UUID filenames

    uuid_pattern = (
        r"^[0-9a-f]{8}-"
        r"[0-9a-f]{4}-"
        r"[0-9a-f]{4}-"
        r"[0-9a-f]{4}-"
        r"[0-9a-f]{12}$"
    )

    if re.fullmatch(uuid_pattern, name):
        return False

    # Exclude non-Tableau assets

    excluded_keywords = [
        "legacy",
        "assistant",
        "chatbot",
        "streamlit",
        "architecture",
        "logo",
        "banner",
        "screenshot_",
    ]

    if any(
        keyword in name
        for keyword in excluded_keywords
    ):
        return False

    return True


# Discover Tableau dashboard assets

dashboard_files = []

for directory in [
    ROOT / "dashboards",
    ROOT / "docs" / "screenshots",
]:

    if directory.exists():

        for path in directory.rglob("*"):

            if is_dashboard_image(path):

                dashboard_files.append(path)


dashboard_files = sorted(
    set(dashboard_files),
    key=lambda path: path.name.lower(),
)


# Prioritise the executive dashboard

dashboard_files.sort(
    key=lambda path: (
        0 if "command_centre" in path.stem.lower()
        else 1,
        path.name.lower(),
    )
)


# Discover Tableau workbooks

workbooks = []

dashboard_directory = ROOT / "dashboards"

if dashboard_directory.exists():

    workbooks = sorted([
        path
        for path in dashboard_directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in [
            ".twb",
            ".twbx",
        ]
    ])


# Verified Tableau Public links
# Add your published dashboard URLs here later.

TABLEAU_LINKS = {
    # "enterprise_ai_command_centre.png":
    # "https://public.tableau.com/views/..."
}


# Business intelligence overview

st.subheader("Reporting Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Dashboard Visuals",
    len(dashboard_files),
)

c2.metric(
    "Tableau Workbooks",
    len(workbooks),
)

c3.metric(
    "Published Links",
    len(TABLEAU_LINKS),
)

trace_count = "Unavailable"

if connected:

    try:

        traces = load_traces()

        trace_count = (
            f'{traces["trace_id"].nunique():,}'
        )

    except Exception:

        trace_count = "Unavailable"

c4.metric(
    "Available AI Traces",
    trace_count,
)

st.divider()


# Sidebar navigation

st.sidebar.header("Dashboard Navigation")

view_mode = st.sidebar.radio(
    "Display Mode",
    [
        "Dashboard Gallery",
        "Individual Dashboard",
    ],
)

st.sidebar.caption(
    "Explore saved Tableau visualisations "
    "and enterprise analytics assets."
)


# Tableau dashboard gallery

st.subheader("Tableau Analytics Gallery")

st.caption(
    "Business intelligence visualisations "
    "developed for AI-INSIGHT-360."
)


def display_dashboard(path):

    with st.container(border=True):

        st.subheader(
            dashboard_title(path)
        )

        st.image(
            str(path),
            width="stretch",
        )

        public_url = TABLEAU_LINKS.get(
            path.name
        )

        if public_url:

            st.link_button(
                "Open Interactive Dashboard",
                public_url,
                width="stretch",
            )

        st.download_button(
            "Download Dashboard",
            data=path.read_bytes(),
            file_name=path.name,
            mime="application/octet-stream",
            key=(
                f"download_"
                f"{path.relative_to(ROOT)}"
            ),
            width="stretch",
        )


if not dashboard_files:

    st.warning(
        "No Tableau dashboard images found. "
        "Check the dashboards and "
        "docs/screenshots directories."
    )

else:

    if view_mode == "Dashboard Gallery":

        for index in range(
            0,
            len(dashboard_files),
            2,
        ):

            columns = st.columns(2)

            with columns[0]:

                display_dashboard(
                    dashboard_files[index]
                )

            if index + 1 < len(dashboard_files):

                with columns[1]:

                    display_dashboard(
                        dashboard_files[index + 1]
                    )

    else:

        selected = st.selectbox(
            "Select Tableau Dashboard",
            dashboard_files,
            format_func=dashboard_title,
        )

        display_dashboard(selected)


# Tableau workbook library

st.divider()

st.subheader("Tableau Workbook Library")

if workbooks:

    for path in workbooks:

        with st.container(border=True):

            left, right = st.columns([3, 1])

            with left:

                st.markdown(
                    f"**{dashboard_title(path)}**"
                )

                st.caption(
                    f"Tableau workbook | "
                    f"{path.stat().st_size / 1024:.1f} KB"
                )

            with right:

                st.download_button(
                    "Download Workbook",
                    data=path.read_bytes(),
                    file_name=path.name,
                    mime="application/octet-stream",
                    key=(
                        f"workbook_"
                        f"{path.relative_to(ROOT)}"
                    ),
                )

else:

    st.info(
        "Tableau workbook files have not "
        "been added to the repository."
    )


# Business intelligence inventory

st.divider()

st.subheader("Dashboard Inventory")

inventory = []

for path in dashboard_files:

    inventory.append({
        "Dashboard": dashboard_title(path),
        "Format": path.suffix.upper().lstrip("."),
        "Size (KB)": round(
            path.stat().st_size / 1024,
            2,
        ),
        "Public Link": (
            "Configured"
            if path.name in TABLEAU_LINKS
            else "Not configured"
        ),
    })

if inventory:

    inventory_df = pd.DataFrame(inventory)

    st.dataframe(
        inventory_df,
        width="stretch",
        hide_index=True,
    )

    st.download_button(
        "Download BI Asset Inventory",
        data=inventory_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="tableau_asset_inventory.csv",
        mime="text/csv",
    )


# Analytics capabilities

st.divider()

st.subheader("Analytics Capabilities")

left, right = st.columns(2)

with left:

    with st.container(border=True):

        st.markdown("""
        ### Operational Analytics

        - AI request monitoring
        - Model performance benchmarking
        - Latency and SLA compliance
        - Agent-level performance
        - Operational reliability
        """)

with right:

    with st.container(border=True):

        st.markdown("""
        ### Strategic Analytics

        - AI cost optimisation
        - Financial forecasting
        - Anomaly investigation
        - Model selection support
        - Decision support
        """)


# Integration information

with st.expander("About Tableau Integration"):

    st.write(
        "The gallery displays saved Tableau "
        "visualisations from the project repository."
    )

    st.write(
        "The Streamlit application connects to "
        "PostgreSQL for current telemetry metrics."
    )

    st.write(
        "Tableau screenshots are static assets. "
        "Interactive Tableau Public dashboards "
        "can be linked after publication."
    )


# Footer

st.divider()

st.caption(
    "AI-INSIGHT-360 | Tableau Analytics"
)

st.caption(
    "Developed by Murali Dheekonda"
)
