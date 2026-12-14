"""Deterministic and Monte Carlo public-housing allocation & move-timing simulator."""


# To execute, run "py -m streamlit run app.py" under folder "inequality_welfare" folder



from dataclasses import dataclass
import json
from pathlib import Path
import random
import statistics
from typing import Any


DATA_DIR = Path(__file__).parent / "data"

DEFAULT_CITY_CAPS = {
    "Taipei": {"mid": 31000, "high": 71000},
    "New Taipei": {"mid": 27000, "high": 62000},
    "Taoyuan": {"mid": 25000, "high": 59000},
}


@dataclass
class HouseholdProfile:
    age: int
    hukou_city: str
    hukou_district: str
    work_hub: str  # "W1".."W6", or "none"/"neither" to trigger hub randomization
    salary_month: float
    wealth: float
    household_adult: int
    children_count: int
    special_status: bool
    current_rent: float
    current_tenure: int
    current_city: str = "Taipei"
    current_commute_min: float = 30.0
    inertia_level: str = "medium"
    allow_marriage_shock: bool = True
    allow_child_shock: bool = True
    allow_job_switch_shock: bool = True

    @property
    def household_size(self) -> int:
        return self.household_adult + self.children_count


def load_inputs() -> tuple[dict[str, Any], dict[str, Any]]:
    with open(DATA_DIR / "housing_sites.json", "r", encoding="utf-8") as f:
        housing_data = json.load(f)
    with open(DATA_DIR / "simulation_config.json", "r", encoding="utf-8") as f:
        config = json.load(f)
    return housing_data, config


def required_room_type(household_size: int) -> str:
    if household_size <= 1:
        return "1BR"
    if household_size <= 3:
        return "2BR"
    return "3BR"


def get_private_rent_subsidy(
    household_size: int,
    age: int,
    special_status: bool,
    current_city: str,
    config: dict[str, Any],
) -> float:
    """Classify household into Rank I/II/III and return monthly subsidy in NTD."""
    if household_size >= 2 and special_status:
        rank = "rank_1"
    elif household_size == 1 and age <= 40 and not special_status:
        rank = "rank_3"
    else:
        rank = "rank_2"

    city_table = config["private_rent_subsidy_ntd"].get(
        current_city,
        config["private_rent_subsidy_ntd"]["New Taipei"],
    )
    return float(city_table[rank])


def get_income_tier(
    per_capita_income: float, special_status: bool, caps: dict[str, int]
) -> str | None:
    if special_status and per_capita_income <= caps["high"]:
        return "low"
    if per_capita_income <= caps["mid"]:
        return "mid"
    if per_capita_income <= caps["high"]:
        return "high"
    return None


def monthly_commute_cost(
    single_tour_min: float, salary_month: float, timevalue_share: float
) -> float:
    return single_tour_min * salary_month * timevalue_share / 240.0


def lookup_age_prob(age: int, table: dict[str, float]) -> float:
    """Match integer age against keys like '18_24', '25_29', '40_54'."""
    for key, prob in table.items():
        low_s, high_s = key.split("_")
        if int(low_s) <= age <= int(high_s):
            return float(prob)
    return 0.0


def draw_work_hub(work_hubs: dict[str, Any], rng: random.Random) -> str:
    hubs = list(work_hubs.keys())
    weights = [float(work_hubs[h]["prob"]) for h in hubs]
    return rng.choices(hubs, weights=weights, k=1)[0]


def estimate_entry_and_win_prob(
    site: dict[str, Any], room_type: str, assumed_annual_turnover: float = 0.12
) -> tuple[float | None, float]:
    """Return (years_until_move_in, win_probability). None means unavailable within 3y."""
    status = site["status"]
    if status == "recruiting":
        if site["quota"][room_type] <= 0:
            return None, 0.0
        return 0.0, float(site["historical_win_rate"])

    if status == "occupied":
        orig = site["original_quota"][room_type]
        queue = site["queue"][room_type]
        if orig <= 0:
            return None, 0.0
        est_wait_years = queue / (orig * assumed_annual_turnover)
        if est_wait_years > 3.0:
            return None, 0.0
        return est_wait_years, 1.0

    # under_construction
    if site["quota"][room_type] <= 0:
        return None, 0.0
    return float(site["expected_years_left"]), float(site.get("historical_win_rate", 0.10))


def simulate_site_deterministic(
    profile: HouseholdProfile,
    site: dict[str, Any],
    housing_data: dict[str, Any],
    config: dict[str, Any],
    horizon_years: int | None = None,
) -> dict[str, Any]:
    defaults = config["simulation_defaults"]
    horizon = horizon_years or defaults["time_frame_years"]
    beta = defaults["annual_discount_factor"]
    g = defaults["income_growth_mean"]
    tv_share = defaults["timevalue_share_of_wage"]
    max_tenure = (
        12 if profile.special_status else defaults["tenure_rules"]["max_general_years"]
    )

    hub = (
        profile.work_hub
        if profile.work_hub in housing_data["work_hubs"]
        else "W1"
    )
    room_type = required_room_type(profile.household_size)
    caps = site.get("income_cap_ntd", DEFAULT_CITY_CAPS[site["city"]])
    per_capita_t0 = profile.salary_month / profile.household_size
    tier_t0 = get_income_tier(per_capita_t0, profile.special_status, caps)

    if tier_t0 is None or site["rents_ntd"][room_type][tier_t0] is None:
        return {
            "id": site["id"],
            "name": site["name"],
            "status": site["status"],
            "eligible": False,
            "reason": "Ineligible income or unit unavailable",
        }

    entry_year, win_prob = estimate_entry_and_win_prob(site, room_type)
    if entry_year is None or entry_year >= horizon:
        return {
            "id": site["id"],
            "name": site["name"],
            "status": site["status"],
            "eligible": False,
            "reason": "Wait time exceeds 3y waitlist validity or horizon",
        }

    move_cost = defaults["moving_cost_per_person_ntd"] * profile.household_size
    inertia_cost = defaults["inertia_cost_default_ntd"][profile.inertia_level]
    switching_cost = move_cost + inertia_cost

    subsidy = get_private_rent_subsidy(
        profile.household_size,
        profile.age,
        profile.special_status,
        profile.current_city,
        config,
    )
    market_rent = float(site["market_rent_ntd"][room_type])
    baseline_rent = (
        market_rent if profile.current_rent >= 999999 else profile.current_rent
    )
    baseline_net_rent = max(0.0, baseline_rent - subsidy)

    site_commute_min = float(site["commute_minutes"][hub])
    in_social = False
    moved_in = False
    years_stayed = 0
    move_out_year = None
    conditional_npv = 0.0

    for yr in range(horizon):
        salary_t = profile.salary_month * ((1 + g) ** yr)
        per_capita_t = salary_t / profile.household_size
        tier_t = get_income_tier(per_capita_t, profile.special_status, caps)

        base_commute = monthly_commute_cost(profile.current_commute_min, salary_t, tv_share)
        site_commute = monthly_commute_cost(site_commute_min, salary_t, tv_share)

        if not moved_in and yr >= entry_year:
            if tier_t is not None:
                in_social = True
                moved_in = True
                conditional_npv -= (beta ** yr) * switching_cost

        if in_social:
            if years_stayed == 3 and tier_t is None:
                in_social = False
                move_out_year = yr
                conditional_npv -= (beta ** yr) * move_cost
            elif years_stayed >= max_tenure:
                in_social = False
                move_out_year = yr
                conditional_npv -= (beta ** yr) * move_cost

        if in_social and tier_t is not None:
            social_rent = float(site["rents_ntd"][room_type][tier_t])
            monthly_gain = (baseline_net_rent + base_commute) - (social_rent + site_commute)
            conditional_npv += (beta ** yr) * (12.0 * monthly_gain)
            years_stayed += 1

    expected_npv = win_prob * conditional_npv
    return {
        "id": site["id"],
        "name": site["name"],
        "status": site["status"],
        "eligible": True,
        "room_type": room_type,
        "tier_t0": tier_t0,
        "district_bonus": profile.hukou_district.lower() == site["district"].lower(),
        "entry_year": round(entry_year, 2),
        "win_prob": win_prob,
        "conditional_npv": round(conditional_npv, 0),
        "expected_npv": round(expected_npv, 0),
        "move_out_year": move_out_year,
    }


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * pct
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def simulate_site_monte_carlo(
    profile: HouseholdProfile,
    site: dict[str, Any],
    housing_data: dict[str, Any],
    config: dict[str, Any],
    n_sims: int = 1000,
    horizon_years: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run N stochastic paths with wage, marriage, childbirth, job-hub, and entry shocks."""
    defaults = config["simulation_defaults"]
    shocks = config["annual_shock_probabilities"]
    horizon = horizon_years or defaults["time_frame_years"]
    beta = defaults["annual_discount_factor"]
    g_mean = defaults["income_growth_mean"]
    g_sd = defaults["income_growth_sd"]
    tv_share = defaults["timevalue_share_of_wage"]
    max_tenure = (
        12 if profile.special_status else defaults["tenure_rules"]["max_general_years"]
    )

    caps = site.get("income_cap_ntd", DEFAULT_CITY_CAPS[site["city"]])
    init_room = required_room_type(profile.household_size)
    init_tier = get_income_tier(
        profile.salary_month / profile.household_size, profile.special_status, caps
    )

    if init_tier is None or site["rents_ntd"][init_room][init_tier] is None:
        return {
            "id": site["id"],
            "name": site["name"],
            "status": site["status"],
            "eligible": False,
            "reason": "Ineligible income or unit unavailable at t=0",
        }

    # Check static supply availability before launching Monte Carlo
    if site["status"] in ("recruiting", "under_construction"):
        if site["quota"][init_room] <= 0:
            return {
                "id": site["id"],
                "name": site["name"],
                "status": site["status"],
                "eligible": False,
                "reason": "Zero quota for household room size",
            }
    elif site["status"] == "occupied" and site["original_quota"][init_room] <= 0:
        return {
            "id": site["id"],
            "name": site["name"],
            "status": site["status"],
            "eligible": False,
            "reason": "Zero original quota for household room size",
        }

    rng = random.Random(seed)
    work_hubs = housing_data["work_hubs"]
    inertia_cost = defaults["inertia_cost_default_ntd"][profile.inertia_level]

    all_npvs: list[float] = []
    winning_npvs: list[float] = []
    move_out_years: list[int] = []
    declined_offers = 0
    forced_exits = 0
    voluntary_exits = 0

    for _ in range(n_sims):
        # 1. Draw entry / lottery outcome for this path
        if site["status"] == "recruiting":
            won_entry = rng.random() < float(site["historical_win_rate"])
            entry_year = 0.0
        elif site["status"] == "occupied":
            turnover = max(0.04, min(0.25, rng.gauss(0.12, 0.03)))
            est_wait = site["queue"][init_room] / (site["original_quota"][init_room] * turnover)
            won_entry = est_wait <= 3.0 and est_wait < horizon
            entry_year = est_wait
        else:  # under_construction
            delay = rng.uniform(-0.25, 0.75)
            entry_year = max(0.25, float(site["expected_years_left"]) + delay)
            win_p = max(0.01, min(0.80, rng.gauss(site.get("historical_win_rate", 0.10), 0.03)))
            won_entry = entry_year < horizon and (rng.random() < win_p)

        if not won_entry:
            all_npvs.append(0.0)
            continue

        # 2. Simulate household path conditional on winning entry
        age_t = profile.age
        adults_t = profile.household_adult
        children_t = profile.children_count
        salary_t = profile.salary_month
        hub_t = (
            profile.work_hub
            if profile.work_hub in work_hubs
            else draw_work_hub(work_hubs, rng)
        )

        leased_room = init_room
        in_social = False
        moved_in = False
        years_stayed = 0
        path_npv = 0.0
        exited = False

        for yr in range(horizon):
            if yr > 0:
                age_t += 1
                g_t = max(-0.20, rng.gauss(g_mean, g_sd))
                salary_t *= 1.0 + g_t

                # Marriage shock (only if currently 1 adult and enabled)
                if profile.allow_marriage_shock and adults_t == 1:
                    if rng.random() < lookup_age_prob(age_t, shocks["p_marry_by_age"]):
                        adults_t = 2
                        partner_ratio = max(0.4, rng.gauss(0.95, 0.25))
                        salary_t += salary_t * partner_ratio

                # Childbirth shock (conditional on adults >= 2)
                if profile.allow_child_shock and adults_t >= 2 and children_t < 5:
                    if rng.random() < lookup_age_prob(age_t, shocks["p_child_if_married_by_age"]):
                        children_t += 1

                # Job hub switch shock
                if profile.allow_job_switch_shock:
                    if rng.random() < lookup_age_prob(age_t, shocks["p_job_hub_switch_by_age"]):
                        hub_t = draw_work_hub(work_hubs, rng)

            hh_size_t = adults_t + children_t
            move_cost_t = defaults["moving_cost_per_person_ntd"] * hh_size_t
            per_capita_t = salary_t / hh_size_t
            tier_t = get_income_tier(per_capita_t, profile.special_status, caps)

            # Determine room size at move-in if not yet moved in
            if not moved_in and not exited and yr >= entry_year:
                candidate_room = required_room_type(hh_size_t)
                # Fall back to init_room if candidate_room isn't offered at this site
                if (
                    tier_t is not None
                    and site["rents_ntd"][candidate_room][tier_t] is not None
                ):
                    leased_room = candidate_room
                elif tier_t is not None and site["rents_ntd"][init_room][tier_t] is not None:
                    leased_room = init_room
                else:
                    tier_t = None

                if tier_t is not None:
                    social_rent_0 = float(site["rents_ntd"][leased_room][tier_t])
                    subsidy_0 = get_private_rent_subsidy(
                        hh_size_t, age_t, profile.special_status, profile.current_city, config
                    )
                    market_rent_0 = float(site["market_rent_ntd"][leased_room])
                    base_rent_0 = (
                        market_rent_0 if profile.current_rent >= 999999 else profile.current_rent
                    )
                    base_net_0 = max(0.0, base_rent_0 - subsidy_0)
                    base_comm_0 = monthly_commute_cost(
                        profile.current_commute_min, salary_t, tv_share
                    )
                    site_comm_0 = monthly_commute_cost(
                        float(site["commute_minutes"][hub_t]), salary_t, tv_share
                    )
                    gain_0 = (base_net_0 + base_comm_0) - (social_rent_0 + site_comm_0)
                    rem_0 = max(1, horizon - yr)
                    if gain_0 <= 0 or (12.0 * gain_0 * min(3, rem_0)) <= (
                        move_cost_t + inertia_cost
                    ):
                        # Rational household declines offer instead of moving in at a loss
                        exited = True
                        declined_offers += 1
                    else:
                        in_social = True
                        moved_in = True
                        path_npv -= (beta ** yr) * (move_cost_t + inertia_cost)

            if in_social:
                # Forced exit checks: Year 3 renewal cap or max tenure cap
                if (years_stayed == 3 and tier_t is None) or (years_stayed >= max_tenure):
                    in_social = False
                    exited = True
                    forced_exits += 1
                    move_out_years.append(yr)
                    path_npv -= (beta ** yr) * move_cost_t

            if in_social and tier_t is not None:
                social_rent = float(site["rents_ntd"][leased_room][tier_t])
                subsidy_t = get_private_rent_subsidy(
                    hh_size_t, age_t, profile.special_status, profile.current_city, config
                )
                market_rent = float(site["market_rent_ntd"][leased_room])
                base_rent = market_rent if profile.current_rent >= 999999 else profile.current_rent
                base_net_rent = max(0.0, base_rent - subsidy_t)

                base_commute = monthly_commute_cost(profile.current_commute_min, salary_t, tv_share)
                site_commute = monthly_commute_cost(
                    float(site["commute_minutes"][hub_t]), salary_t, tv_share
                )
                monthly_gain = (base_net_rent + base_commute) - (social_rent + site_commute)

                # Voluntary early exit in later years if shocks make staying worse than moving out
                rem_years = max(1, horizon - yr)
                if years_stayed >= 1 and monthly_gain < 0 and (
                    -12.0 * monthly_gain * min(2, rem_years)
                ) > (move_cost_t + inertia_cost):
                    in_social = False
                    exited = True
                    voluntary_exits += 1
                    move_out_years.append(yr)
                    path_npv -= (beta ** yr) * move_cost_t
                else:
                    path_npv += (beta ** yr) * (12.0 * monthly_gain)
                    years_stayed += 1

        all_npvs.append(path_npv)
        winning_npvs.append(path_npv)

    winning_sorted = sorted(winning_npvs)
    n_wins = len(winning_npvs)
    return {
        "id": site["id"],
        "name": site["name"],
        "status": site["status"],
        "eligible": True,
        "effective_win_rate": round(n_wins / n_sims, 4),
        "expected_npv": round(statistics.mean(all_npvs), 0),
        "cond_mean_npv": round(statistics.mean(winning_npvs), 0) if n_wins else 0.0,
        "cond_p10_npv": round(_percentile(winning_sorted, 0.10), 0),
        "cond_p50_npv": round(_percentile(winning_sorted, 0.50), 0),
        "cond_p90_npv": round(_percentile(winning_sorted, 0.90), 0),
        "declined_rate": round(declined_offers / n_wins, 3) if n_wins else 0.0,
        "forced_exit_rate": round(forced_exits / n_wins, 3) if n_wins else 0.0,
        "voluntary_exit_rate": round(voluntary_exits / n_wins, 3) if n_wins else 0.0,
        "avg_move_out_year": round(statistics.mean(move_out_years), 2) if move_out_years else None,
    }


def main() -> None:
    housing_data, config = load_inputs()

    sample_user = HouseholdProfile(
        age=28,
        hukou_city="Taichung",
        hukou_district="West",
        work_hub="W1",
        salary_month=48000,
        wealth=350000,
        household_adult=1,
        children_count=0,
        special_status=False,
        current_rent=16000,
        current_tenure=1,
        current_city="Taipei",
        current_commute_min=25,
        inertia_level="medium",
    )

    mc_results = [
        simulate_site_monte_carlo(sample_user, site, housing_data, config, n_sims=1000)
        for site in housing_data["sites"]
    ]
    eligible = sorted(
        [r for r in mc_results if r["eligible"]],
        key=lambda x: x["expected_npv"],
        reverse=True,
    )

    print("=== Monte Carlo Housing Recommendation (1,000 Paths, 6-Year Horizon) ===")
    for r in eligible:
        print(
            f"{r['id']} {r['name']} ({r['status']}): "
            f"Win={r['effective_win_rate']:.1%}, "
            f"ExpNPV=NT${r['expected_npv']:,.0f}, "
            f"CondMedian=NT${r['cond_p50_npv']:,.0f} "
            f"[P10=NT${r['cond_p10_npv']:,.0f}, P90=NT${r['cond_p90_npv']:,.0f}], "
            f"Declined={r['declined_rate']:.1%}, "
            f"ForcedExit={r['forced_exit_rate']:.1%}, "
            f"VolExit={r['voluntary_exit_rate']:.1%}"
        )

    print("\n=== Filtered Out ===")
    for r in mc_results:
        if not r["eligible"]:
            print(f"{r['id']} {r['name']}: {r['reason']}")


if __name__ == "__main__":
    main()
