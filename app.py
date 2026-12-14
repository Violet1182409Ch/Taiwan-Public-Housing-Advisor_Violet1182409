"""Streamlit MVP: Taiwan Social Housing Decision & Policy Simulator (Monte Carlo + gpt-4o RAG)."""

from __future__ import annotations

import copy
import os
import time
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
import pandas as pd
import streamlit as st

import rag
import simulator

load_dotenv()

GPT4O_INPUT_COST_PER_1M = 2.50
GPT4O_OUTPUT_COST_PER_1M = 10.00
MAX_AI_CALLS_PER_SESSION = 8

st.set_page_config(
    page_title="Taiwan Social Housing Advisor",
    page_icon="🏠",
    layout="wide",
)


def get_api_key(user_key: str) -> str:
    if user_key.strip():
        return user_key.strip()
    env_key = os.getenv("OPENAI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("OPENAI_API_KEY", "")).strip()
    except Exception:
        return ""


def build_rag_query(profile: simulator.HouseholdProfile, top_sites: list[dict[str, Any]]) -> str:
    terms = ["社會住宅 申請資格 家庭成員 所得 財產 租金補貼 3+3 租期"]
    if profile.hukou_city != profile.current_city:
        terms.append("未設籍 就學就業戶 在地區里戶 證明文件")
    if profile.children_count > 0:
        terms.append("育兒加籤 婚育戶 未成年子女")
    if profile.special_status:
        terms.append("評點制 特殊情形身分戶 低收入戶 弱勢")
    for s in top_sites[:3]:
        terms.append(f"{s['name']} {s['status']}")
    return " ".join(terms)


def call_gpt4o_brief(
    api_key: str,
    profile: simulator.HouseholdProfile,
    mc_results: list[dict[str, Any]],
    subsidy_ntd: float,
    retrieved_chunks: list[dict[str, Any]],
    user_question: str | None = None,
) -> tuple[str, dict[str, Any]]:
    client = OpenAI(api_key=api_key)

    context_blocks = "\n\n".join(
        f"[{i+1}] Source: {c['source']} (p.{c['page']}, score={c['score']})\n{c['text']}"
        for i, c in enumerate(retrieved_chunks)
    )
    compact_results = [
        {
            "id": r["id"],
            "name": r["name"],
            "status": r["status"],
            "eligible": r["eligible"],
            "effective_win_rate": r.get("effective_win_rate"),
            "expected_npv_ntd": r.get("expected_npv"),
            "cond_median_npv_ntd": r.get("cond_p50_npv"),
            "cond_p10_npv_ntd": r.get("cond_p10_npv"),
            "cond_p90_npv_ntd": r.get("cond_p90_npv"),
            "declined_rate": r.get("declined_rate"),
            "forced_exit_rate": r.get("forced_exit_rate"),
            "voluntary_exit_rate": r.get("voluntary_exit_rate"),
            "avg_move_out_year": r.get("avg_move_out_year"),
            "reason": r.get("reason"),
        }
        for r in mc_results
    ]

    system_prompt = (
        "You are an objective Taiwan public-housing policy & household decision advisor. "
        "You MUST ground every quantitative claim strictly in the provided Monte Carlo output "
        "and every legal/eligibility claim strictly in the retrieved regulation excerpts, citing "
        "[Source: filename, p.X]. Never invent numbers, win rates, or rules not present in the context. "
        "If the retrieved excerpts do not cover a specific question, say so explicitly."
    )

    if user_question:
        user_prompt = (
            f"User Question: {user_question}\n\n"
            f"Household Profile: {profile}\n"
            f"Baseline Private Rent Subsidy: NT${subsidy_ntd:,.0f}/month\n\n"
            f"Monte Carlo Results:\n{compact_results}\n\n"
            f"Retrieved Regulations:\n{context_blocks}"
        )
    else:
        user_prompt = (
            "Write a concise, actionable housing strategy brief with 4 sections:\n"
            "1. **Eligibility & Hidden Bonuses**: Check hukou vs work/study track (就學就業 / 在地區里), "
            "child/marriage bonuses (育兒加籤 / 婚育戶), special-status scoring (評點制), and private rent subsidy.\n"
            "2. **Recommended Application & Move-Timing Plan**: Explain the top sites from the Monte Carlo "
            "results, why negative/0 ExpNPV sites are declined, and what P10-P90 / exit risks mean.\n"
            "3. **Required Documents & Traps to Watch**: Cite specific documents and 3-year renewal / asset rules.\n"
            "4. **Limitations**: Briefly note key uncertainties (unmodeled future policy changes, estimated pipeline rents).\n\n"
            f"Household Profile: {profile}\n"
            f"Baseline Private Rent Subsidy: NT${subsidy_ntd:,.0f}/month\n\n"
            f"Monte Carlo Results:\n{compact_results}\n\n"
            f"Retrieved Regulations:\n{context_blocks}"
        )

    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model="gpt-4o",
        temperature=0.2,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    latency_s = time.perf_counter() - t0
    usage = resp.usage
    in_tok = usage.prompt_tokens if usage else 0
    out_tok = usage.completion_tokens if usage else 0
    cost_usd = (in_tok / 1_000_000) * GPT4O_INPUT_COST_PER_1M + (
        out_tok / 1_000_000
    ) * GPT4O_OUTPUT_COST_PER_1M

    meta = {
        "latency_s": round(latency_s, 2),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "cost_usd": round(cost_usd, 5),
    }
    return resp.choices[0].message.content or "", meta


def main() -> None:
    housing_data, base_config = simulator.load_inputs()

    if "ai_calls" not in st.session_state:
        st.session_state.ai_calls = 0
    if "ai_brief" not in st.session_state:
        st.session_state.ai_brief = None
    if "ai_meta" not in st.session_state:
        st.session_state.ai_meta = None
    if "ai_chunks" not in st.session_state:
        st.session_state.ai_chunks = []

    st.title("🏠 Taiwan Social Housing Decision & Policy Simulator")
    st.caption(
        "Dynamic Monte Carlo allocation simulator + gpt-4o RAG policy interpreter "
        "(Taipei, New Taipei & Taoyuan)"
    )

    # --- Sidebar Input Form ---
    with st.sidebar:
        st.header("1. Household Profile")
        age = st.slider("Age", 18, 54, 28)
        hukou_city = st.selectbox("Hukou City (戶籍縣市)", ["Taichung", "Taipei", "New Taipei", "Taoyuan", "Kaohsiung", "Other"])
        hukou_district = st.text_input("Hukou District (戶籍區)", value="West")
        current_city = st.selectbox("Current Rental City", ["Taipei", "New Taipei", "Taoyuan"])

        hub_options = list(housing_data["work_hubs"].keys()) + ["none", "neither"]
        hub_labels = {
            **{k: f"{k} - {v['name']}" for k, v in housing_data["work_hubs"].items()},
            "none": "none (looking for job -> randomized)",
            "neither": "neither (outside Taipei -> randomized)",
        }
        work_hub = st.selectbox("Primary Work Hub", hub_options, format_func=lambda x: hub_labels[x])

        salary_month = st.number_input("Household Monthly Salary (NTD)", min_value=0, max_value=500000, value=48000, step=2000)
        wealth = st.number_input("Total Household Wealth (NTD)", min_value=0, max_value=50000000, value=350000, step=50000)

        col_a, col_c = st.columns(2)
        with col_a:
            household_adult = st.number_input("Adults", min_value=1, max_value=4, value=1)
        with col_c:
            children_count = st.number_input("Children", min_value=0, max_value=5, value=0)

        special_status = st.checkbox("Special / Low-Income Status (弱勢/低收)", value=False)
        no_current_rent = st.checkbox("No current rent / expiring dorm (use market rent baseline)", value=False)
        current_rent = 1_000_000 if no_current_rent else st.number_input(
            "Current Monthly Rent (NTD)", min_value=0, max_value=150000, value=16000, step=1000
        )
        current_commute_min = st.slider("Current One-Way Commute (min)", 0, 120, 25)
        current_tenure = st.number_input("Current Tenure (years)", min_value=0, max_value=30, value=1)

        st.header("2. Simulation & Behavioral Settings")
        inertia_level = st.select_slider("Moving Inertia Cost", options=["low", "medium", "high"], value="medium")
        horizon_years = st.slider("Horizon (Years)", 3, 10, 6)
        timevalue_pct = st.slider("Commute Time Value (% of hourly wage)", 25, 100, 25, step=5)
        n_sims = st.select_slider("Monte Carlo Paths", options=[250, 500, 1000, 2000], value=1000)

        allow_marriage = st.checkbox("Simulate marriage shock", value=(household_adult == 1))
        allow_child = st.checkbox("Simulate childbirth shock", value=True)
        allow_job_switch = st.checkbox("Simulate job-hub switch shock", value=True)

        st.header("3. OpenAI Settings (Optional for AI Tab)")
        user_api_key = st.text_input("OpenAI API Key (leave blank if using .env/Secrets)", type="password")

    config = copy.deepcopy(base_config)
    config["simulation_defaults"]["time_frame_years"] = horizon_years
    config["simulation_defaults"]["timevalue_share_of_wage"] = timevalue_pct / 100.0

    profile = simulator.HouseholdProfile(
        age=age,
        hukou_city=hukou_city,
        hukou_district=hukou_district,
        work_hub=work_hub,
        salary_month=float(salary_month),
        wealth=float(wealth),
        household_adult=int(household_adult),
        children_count=int(children_count),
        special_status=special_status,
        current_rent=float(current_rent),
        current_tenure=int(current_tenure),
        current_city=current_city,
        current_commute_min=float(current_commute_min),
        inertia_level=inertia_level,
        allow_marriage_shock=allow_marriage,
        allow_child_shock=allow_child,
        allow_job_switch_shock=allow_job_switch,
    )

    mc_results = [
        simulator.simulate_site_monte_carlo(
            profile, site, housing_data, config, n_sims=n_sims, horizon_years=horizon_years
        )
        for site in housing_data["sites"]
    ]
    eligible_results = sorted(
        [r for r in mc_results if r["eligible"]],
        key=lambda x: x["expected_npv"],
        reverse=True,
    )
    subsidy = simulator.get_private_rent_subsidy(
        profile.household_size, profile.age, profile.special_status, profile.current_city, config
    )

    tab1, tab2, tab3 = st.tabs(
        ["📊 Simulation & Recommendations", "🤖 AI Policy Brief (gpt-4o + RAG)", "⚖️ Welfare & Inequality Explorer"]
    )

    with tab1:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Room Type Needed", simulator.required_room_type(profile.household_size))
        m2.metric("Private Rent Subsidy", f"NT${subsidy:,.0f}/mo")
        if eligible_results:
            best = eligible_results[0]
            m3.metric("Top Site (ExpNPV)", f"{best['id']} {best['name']}", f"NT${best['expected_npv']:,.0f}")
            best_cond = max(eligible_results, key=lambda x: x["cond_p50_npv"])
            m4.metric("Best Conditional Median", f"{best_cond['id']} {best_cond['name']}", f"NT${best_cond['cond_p50_npv']:,.0f}")
        else:
            m3.metric("Top Site", "None eligible")
            m4.metric("Best Conditional Median", "N/A")

        if eligible_results:
            df = pd.DataFrame(eligible_results)
            st.subheader("Ranked Housing Options (Monte Carlo)")
            display_cols = [
                "id", "name", "status", "effective_win_rate", "expected_npv",
                "cond_p50_npv", "cond_p10_npv", "cond_p90_npv",
                "declined_rate", "forced_exit_rate", "voluntary_exit_rate", "avg_move_out_year",
            ]
            st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

            st.subheader("Expected NPV vs. Conditional Median NPV (NTD)")
            chart_df = df.set_index("name")[["expected_npv", "cond_p50_npv"]]
            st.bar_chart(chart_df)

        ineligible = [r for r in mc_results if not r["eligible"]]
        if ineligible:
            with st.expander(f"Filtered-out sites ({len(ineligible)})"):
                st.dataframe(pd.DataFrame(ineligible)[["id", "name", "status", "reason"]], use_container_width=True, hide_index=True)

    with tab2:
        api_key = get_api_key(user_api_key)
        index_data = rag.load_index()

        col_idx1, col_idx2 = st.columns([2, 1])
        with col_idx1:
            if index_data is None:
                st.warning("RAG index (`data/rag_index.json`) not built yet. Build it once to enable policy retrieval.")
            else:
                mode = index_data.get("embedding_model") or "keyword-only"
                st.success(f"RAG Index Ready: {index_data['chunk_count']} chunks loaded (mode: {mode}).")
        with col_idx2:
            if st.button("Build / Rebuild RAG Index"):
                with st.spinner("Extracting PDFs & TXT files in data/..."):
                    payload = rag.build_index(api_key=api_key or None, with_embeddings=bool(api_key))
                st.success(f"Built index with {payload['chunk_count']} chunks!")
                st.rerun()

        if not api_key:
            st.info("Add `OPENAI_API_KEY` to `.env`, Streamlit Secrets, or the sidebar to run `gpt-4o` interpretation.")
        elif index_data is not None:
            remaining = MAX_AI_CALLS_PER_SESSION - st.session_state.ai_calls
            st.caption(f"Session AI calls remaining: {remaining}/{MAX_AI_CALLS_PER_SESSION}")

            if st.button("Generate AI Strategy & Eligibility Brief (gpt-4o)", disabled=(remaining <= 0)):
                query = build_rag_query(profile, eligible_results)
                with st.spinner("Retrieving regulations & generating gpt-4o brief..."):
                    chunks = rag.retrieve_chunks(query, top_k=6, api_key=api_key)
                    brief, meta = call_gpt4o_brief(api_key, profile, mc_results, subsidy, chunks)
                st.session_state.ai_calls += 1
                st.session_state.ai_brief = brief
                st.session_state.ai_meta = meta
                st.session_state.ai_chunks = chunks

            if st.session_state.ai_brief:
                meta = st.session_state.ai_meta
                st.caption(
                    f"Model: `gpt-4o` | Latency: {meta['latency_s']}s | "
                    f"Tokens: {meta['input_tokens']} in / {meta['output_tokens']} out | "
                    f"Est. Cost: ${meta['cost_usd']:.5f}"
                )
                st.markdown(st.session_state.ai_brief)
                with st.expander("Retrieved Regulation Snippets Used by RAG"):
                    for c in st.session_state.ai_chunks:
                        st.markdown(f"**{c['source']} (p.{c['page']}, score={c['score']})**")
                        st.write(c["text"])

            follow_up = st.text_input("Ask a follow-up policy question (e.g., 'What documents prove 就學就業?')")
            if st.button("Ask gpt-4o", disabled=(remaining <= 0 or not follow_up.strip())):
                with st.spinner("Searching regulations & answering..."):
                    q_chunks = rag.retrieve_chunks(follow_up, top_k=5, api_key=api_key)
                    ans, q_meta = call_gpt4o_brief(
                        api_key, profile, mc_results, subsidy, q_chunks, user_question=follow_up
                    )
                st.session_state.ai_calls += 1
                st.caption(
                    f"Latency: {q_meta['latency_s']}s | Cost: ${q_meta['cost_usd']:.5f}"
                )
                st.markdown(ans)

    with tab3:
        st.subheader("Distributional Comparison Across Household Archetypes")
        st.write("Compare how Taiwan's lottery + tiered-rent system treats three different households.")
        if st.button("Run 3-Archetype Welfare Comparison (500 paths each)"):
            archetypes = {
                "Low-Income Single Parent (NT$30k, 1 adult + 1 child)": simulator.HouseholdProfile(
                    age=32, hukou_city="Taipei", hukou_district="Wanhua", work_hub="W1",
                    salary_month=30000, wealth=150000, household_adult=1, children_count=1,
                    special_status=True, current_rent=18000, current_tenure=2, current_city="Taipei",
                ),
                "Young Migrant Worker (NT$48k, single, Taichung hukou)": simulator.HouseholdProfile(
                    age=28, hukou_city="Taichung", hukou_district="West", work_hub="W1",
                    salary_month=48000, wealth=350000, household_adult=1, children_count=0,
                    special_status=False, current_rent=16000, current_tenure=1, current_city="Taipei",
                ),
                "Dual-Income Couple (NT$110k, 2 adults, near cap)": simulator.HouseholdProfile(
                    age=34, hukou_city="New Taipei", hukou_district="Banqiao", work_hub="W2",
                    salary_month=110000, wealth=1200000, household_adult=2, children_count=0,
                    special_status=False, current_rent=28000, current_tenure=2, current_city="New Taipei",
                ),
            }
            summary_rows = []
            with st.spinner("Simulating 3 archetypes..."):
                for label, arch in archetypes.items():
                    res = [
                        simulator.simulate_site_monte_carlo(arch, s, housing_data, config, n_sims=500)
                        for s in housing_data["sites"]
                    ]
                    elig = [r for r in res if r["eligible"]]
                    best_r = max(elig, key=lambda x: x["expected_npv"]) if elig else None
                    sub = simulator.get_private_rent_subsidy(
                        arch.household_size, arch.age, arch.special_status, arch.current_city, config
                    )
                    summary_rows.append(
                        {
                            "Archetype": label,
                            "Eligible Sites": len(elig),
                            "Private Subsidy (NTD/mo)": sub,
                            "Best Site": f"{best_r['id']} {best_r['name']}" if best_r else "None",
                            "Best ExpNPV (NTD)": best_r["expected_npv"] if best_r else 0,
                            "Best CondMedian (NTD)": best_r["cond_p50_npv"] if best_r else 0,
                        }
                    )
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
