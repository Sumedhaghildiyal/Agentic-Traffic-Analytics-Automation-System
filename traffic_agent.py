import pandas as pd
import numpy as np
from openpyxl import load_workbook
from openpyxl.cell.cell import MergedCell
from typing import TypedDict, List, Dict

from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models import ChatOllama


# =====================================================
# CONFIG
# =====================================================
INPUT_FILE = "traaffic_task.xlsx"
INPUT_SHEET = "Traffic-Status"

OUTPUT_FILE = "Traffic-output.xlsx"
OUTPUT_SHEET = "Traffic-Status"

OLLAMA_MODEL = "llama3:latest"


# =====================================================
# STATE
# =====================================================
class TrafficState(TypedDict):
    df: pd.DataFrame
    wb: object
    ws: object
    tables: List[Dict]
    insights: Dict[int, str]


# =====================================================
# HELPERS
# =====================================================
def is_header_row(row):
    row = [str(x).lower() if x is not None else "" for x in row]
    return any("month" in c for c in row) and sum("202" in c for c in row) >= 2


def find_col(col_map, keyword):
    for name, idx in col_map.items():
        if keyword in name:
            return idx
    return None


# =====================================================
# AGENT 1 — LOAD EXCEL
# =====================================================
def load_excel(state: TrafficState) -> TrafficState:
    wb = load_workbook(INPUT_FILE)
    ws = wb[INPUT_SHEET]

    state["wb"] = wb
    state["ws"] = ws
    state["df"] = pd.DataFrame(ws.values)
    state["tables"] = []
    state["insights"] = {}

    return state


# =====================================================
# AGENT 2 — LOCATE TABLES
# =====================================================
def locate_tables(state: TrafficState) -> TrafficState:
    df = state["df"]
    tables = []

    i = 0
    while i < len(df):
        if is_header_row(df.iloc[i]):
            headers = df.iloc[i].tolist()

            col_map = {}
            for idx, h in enumerate(headers):
                if pd.notna(h):
                    col_map[str(h).strip().lower()] = idx

            j = i + 1
            while j < len(df) and not df.iloc[j].isna().all():
                j += 1

            tables.append({
                "header_row": i,
                "start": i + 1,
                "end": j - 1,
                "cols": col_map
            })

            i = j
        else:
            i += 1

    if not tables:
        raise ValueError("❌ No tables detected")

    state["tables"] = tables
    return state


# =====================================================
# AGENT 3 — CALCULATE METRICS (FIXED)
# =====================================================
def calculate_metrics(state: TrafficState) -> TrafficState:
    df = state["df"]

    MONTHS = [
        "jan","feb","march","april","may","june",
        "july","aug","sep","oct","nov","dec"
    ]

    for table in state["tables"]:
        c = table["cols"]

        month_col = find_col(c, "month")
        y23_col = find_col(c, "2023")
        y24_col = find_col(c, "2024")
        y25_col = find_col(c, "2025")
        yoy_col = find_col(c, "yoy")
        lm_col = find_col(c, "lm")

        if None in (month_col, y23_col, y24_col, y25_col, yoy_col, lm_col):
            continue

        prev_2025 = None
        pct_change_row = None

        total_2023 = 0
        total_2024 = 0

        for r in range(table["start"], table["end"] + 1):
            label = str(df.iat[r, month_col]).strip().lower()

            v23 = pd.to_numeric(df.iat[r, y23_col], errors="coerce")
            v24 = pd.to_numeric(df.iat[r, y24_col], errors="coerce")
            v25 = pd.to_numeric(df.iat[r, y25_col], errors="coerce")

            if label == "% change":
                pct_change_row = r
                continue

            if label not in MONTHS:
                continue

            # -------- YOY --------
            if pd.notna(v23) and pd.notna(v24) and v23 != 0:
                df.iat[r, yoy_col] = round((v24 - v23) / v23, 4)
            else:
                df.iat[r, yoy_col] = ""

            # -------- LM --------
            if prev_2025 is not None and pd.notna(v25) and prev_2025 != 0:
                df.iat[r, lm_col] = round((v25 - prev_2025) / prev_2025, 4)
            else:
                df.iat[r, lm_col] = ""

            if pd.notna(v25):
                prev_2025 = v25

            # -------- TOTALS FOR % CHANGE --------
            if pd.notna(v23):
                total_2023 += v23
            if pd.notna(v24):
                total_2024 += v24

        # -------- TOTAL % CHANGE (CORRECT) --------
        if pct_change_row is not None and total_2023 != 0:
            df.iat[pct_change_row, y24_col] = round(
                (total_2024 - total_2023) / total_2023, 4
            )
            df.iat[pct_change_row, yoy_col] = ""
            df.iat[pct_change_row, lm_col] = ""

    state["df"] = df
    return state


# =====================================================
# AGENT 4 — GENERATE INSIGHTS
# =====================================================
def generate_insights(state: TrafficState) -> TrafficState:
    llm = ChatOllama(model=OLLAMA_MODEL, temperature=0.0)
    insights = {}

    for idx, table in enumerate(state["tables"], start=1):
        sub_df = state["df"].iloc[table["start"]:table["end"] + 1]

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a DIGITAL MARKETING ANALYST. "
             "Do NOT calculate or invent percentages. "
             "Base insights ONLY on visible trends."),
            ("user", f"""
Generate EXACTLY 3 insights in the format below.
Each insight must be ONE sentence only.

FORMAT:
Insight 1: <YOY trend>
Insight 2: <Month-wise movement>
Insight 3: <Anomalies>

DATA:
{sub_df.to_string(index=False)}
""")
        ])

        response = llm.invoke(prompt.format_messages())
        insights[idx] = response.content.strip()

    state["insights"] = insights
    return state


# =====================================================
# AGENT 5 — PLACE INSIGHTS
# =====================================================
def place_insights(state: TrafficState) -> TrafficState:
    df = state["df"]

    for idx, table in enumerate(state["tables"], start=1):
        text = state["insights"].get(idx)
        if not text:
            continue

        header_row = table["header_row"]

        last_col = max(
            i for i, v in enumerate(df.iloc[header_row]) if pd.notna(v)
        )
        insight_col = last_col + 1

        while df.shape[1] <= insight_col:
            df[df.shape[1]] = ""

        df.iat[header_row, insight_col] = "Insights"

        for offset, line in enumerate(text.splitlines(), start=1):
            if line.strip():
                df.iat[header_row + offset, insight_col] = line.strip()

    state["df"] = df
    return state


# =====================================================
# AGENT 6 — WRITE OUTPUT (FORMAT SAFE)
# =====================================================
def write_output(state: TrafficState) -> TrafficState:
    ws = state["ws"]
    df = state["df"]

    for r in range(df.shape[0]):
        for c in range(df.shape[1]):
            cell = ws.cell(row=r + 1, column=c + 1)
            if isinstance(cell, MergedCell):
                continue
            cell.value = df.iat[r, c]

    state["wb"].save(OUTPUT_FILE)
    print(f"✅ Output generated correctly: {OUTPUT_FILE}")
    return state


# =====================================================
# LANGGRAPH BUILD
# =====================================================
def build_graph():
    g = StateGraph(TrafficState)

    g.add_node("load_excel", load_excel)
    g.add_node("locate_tables", locate_tables)
    g.add_node("calculate_metrics", calculate_metrics)
    g.add_node("generate_insights", generate_insights)
    g.add_node("place_insights", place_insights)
    g.add_node("write_output", write_output)

    g.set_entry_point("load_excel")
    g.add_edge("load_excel", "locate_tables")
    g.add_edge("locate_tables", "calculate_metrics")
    g.add_edge("calculate_metrics", "generate_insights")
    g.add_edge("generate_insights", "place_insights")
    g.add_edge("place_insights", "write_output")
    g.add_edge("write_output", END)

    return g.compile()


# =====================================================
# RUN
# =====================================================
def run():
    app = build_graph()
    app.invoke({})


if __name__ == "__main__":
    run()