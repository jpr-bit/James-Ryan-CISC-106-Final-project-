from dataclasses import dataclass
import matplotlib.pyplot as plt
from drafter import *
from bakery import assert_equal

# Concept2 color styling and two-column table layout
add_website_css(
    "body",
    "background-color: #ECF1F5; color: #003057; font-family: Arial, sans-serif; "
    "max-width: 820px; margin: 20px auto; padding: 16px;",
)
add_website_css(
    "h1",
    "background-color: #003057; color: #FFFFFF; padding: 12px 16px; "
    "border-bottom: 4px solid #78BE20; border-radius: 4px;",
)
add_website_css(
    "table",
    "width: 100%; border-collapse: collapse; background-color: #FFFFFF; margin: 12px 0;",
)
add_website_css(
    "td",
    "padding: 8px 12px; border-bottom: 1px solid #D9E2EC;",
)
add_website_css(
    "td:first-child",
    "width: 38%; background-color: #F8FAFC;",
)
add_website_css(
    "td:nth-child(2)",
    "width: 62%; font-size: 13px; color: #486581;",
)
add_website_css(
    "input, select",
    "width: 90%; padding: 6px; border: 1px solid #009CDE; border-radius: 4px; color: #003057;",
)
add_website_css(
    "input[type=checkbox]",
    "width: auto;",
)
add_website_css(
    "button, input[type=submit]",
    "background-color: #003057; color: #FFFFFF; border: 2px solid #009CDE; "
    "padding: 8px 14px; margin: 6px 6px 4px 0; border-radius: 4px; cursor: pointer;",
)


@dataclass
class Prediction:
    workout_label: str
    target_distance: int
    predicted_split: str
    total_time: str
    watts: float
    rate_note: str
    hr_note: str
    is_goal_met: bool


@dataclass
class State:
    piece_unit: str
    reps: int
    rep_amount: float
    rest_input: str
    rate_cap: int
    split_minutes: int
    split_seconds: float
    target_distance: int
    heart_rate: int
    weight_lbs: float
    saved_predictions: list[Prediction]


def to_int(text: str, default: int) -> int:
    cleaned = text.strip()
    if cleaned.isdigit():
        return int(cleaned)
    return default


def to_float(text: str, default: float) -> float:
    cleaned = text.strip()
    if cleaned != "" and cleaned.replace(".", "", 1).isdigit():
        return float(cleaned)
    return default


def parse_rest(text: str) -> float:
    # handles formats like "1:30", "90s", or "2" and returns minutes
    cleaned = text.strip().lower()
    if cleaned == "":
        return 0.0

    if ":" in cleaned:
        parts = cleaned.split(":")
        if len(parts) == 2:
            mins = to_int(parts[0], 0)
            secs = to_float(parts[1], 0.0)
            return mins + (secs / 60.0)
        return 0.0

    if cleaned.endswith("s"):
        secs = to_float(cleaned[:-1], 0.0)
        return secs / 60.0

    return to_float(cleaned, 0.0)


def format_rest(rest_mins: float) -> str:
    total_sec = int(round(rest_mins * 60))
    mins = total_sec // 60
    secs = total_sec % 60
    if secs < 10:
        return f"{mins}:0{secs}"
    return f"{mins}:{secs}"


def format_time(total_sec: float) -> str:
    rounded = round(total_sec, 1)
    mins = int(rounded // 60)
    secs = round(rounded % 60, 1)
    if secs < 10:
        return f"{mins}:0{secs}"
    return f"{mins}:{secs}"


def calc_watts(split_sec: float) -> float:
    # Concept2 formula: W = 2.80 / pace^3
    if split_sec <= 0:
        return 0.0
    pace = split_sec / 500.0
    return round(2.80 / (pace ** 3), 1)


def get_rep_meters(unit: str, amount: float, split_sec: float) -> float:
    if unit == "Minutes" and split_sec > 0:
        return ((amount * 60.0) / split_sec) * 500.0
    return amount


def get_open_rate(total_meters: float) -> float:
    if total_meters <= 0:
        return 32.0
    est_rate = 32.0 * ((2000.0 / total_meters) ** 0.11)
    if est_rate < 24.0:
        est_rate = 24.0
    elif est_rate > 38.0:
        est_rate = 38.0
    return round(est_rate, 1)


def predict_split(
    split_sec: float,
    unit: str,
    reps: int,
    amount: float,
    rest_mins: float,
    rate_cap: int,
    target_dist: int,
    hr: int,
) -> float:
    rep_meters = get_rep_meters(unit, amount, split_sec)
    total_meters = reps * rep_meters
    if total_meters <= 0 or target_dist <= 0:
        return split_sec

    # add time back if the workout had rest between intervals
    rest_penalty = 0.0
    if reps > 1 and rest_mins > 0:
        rest_penalty = (reps - 1) * 0.30 * rest_mins
        if rest_penalty > 8.0:
            rest_penalty = 8.0

    adjusted_split = split_sec + rest_penalty

    # convert rate-capped split to open-rate equivalent
    open_rate = get_open_rate(total_meters)
    if rate_cap > 0 and rate_cap < open_rate:
        capped_spm = float(rate_cap)
        if capped_spm < 16.0:
            capped_spm = 16.0
        adjusted_split = adjusted_split * ((capped_spm / open_rate) ** 0.10)

    # Riegel distance scaling
    predicted = adjusted_split * ((target_dist / total_meters) ** 0.06)

    # slight adjustment if heart rate was steady state
    if hr > 0 and hr < 160 and predicted > 5.0:
        predicted = predicted - 0.5

    return predicted


def get_test_distances(target_dist: int) -> list[int]:
    distances = [500, 1000, 2000, 5000, 6000, 10000]
    if target_dist > 0 and target_dist not in distances:
        distances.append(target_dist)
        distances.sort()
    return distances


def make_label(unit: str, reps: int, amount: float, rest_mins: float, rate_cap: int) -> str:
    if amount == int(amount):
        amt_str = str(int(amount))
    else:
        amt_str = str(amount)

    if unit == "Minutes":
        suffix = "min"
    else:
        suffix = "m"

    if reps <= 1:
        label = f"{amt_str}{suffix}"
    else:
        label = f"{reps}x{amt_str}{suffix}"

    if rate_cap > 0:
        label = f"{label} @{rate_cap}spm"
    if reps > 1 and rest_mins > 0:
        label = f"{label} ({format_rest(rest_mins)} r)"

    return label


def get_rate_note(rate_cap: int, open_rate: float, watts: float) -> str:
    if rate_cap <= 0:
        return f"Open rate (~{open_rate} spm)"
    wps = round((watts * 60.0) / rate_cap, 1)
    return f"Capped at {rate_cap} spm ({wps} J/stroke)"


def get_hr_note(hr: int) -> str:
    if hr <= 0:
        return "Not tracked"
    if hr < 160:
        return f"{hr} bpm (Steady state)"
    elif hr < 180:
        return f"{hr} bpm (Threshold)"
    else:
        return f"{hr} bpm (Max effort)"


@route
def index(state: State) -> Page:
    rate_default = ""
    if state.rate_cap > 0:
        rate_default = str(state.rate_cap)

    hr_default = ""
    if state.heart_rate > 0:
        hr_default = str(state.heart_rate)

    rows = [
        [
            SelectBox("unit", ["Meters", "Minutes"], state.piece_unit),
            "Choose Meters for distance pieces or Minutes for timed pieces",
        ],
        [
            TextBox("reps_str", str(state.reps)),
            "Number of intervals (use 1 for a single piece)",
        ],
        [
            TextBox("amount_str", str(state.rep_amount)),
            "Meters or minutes per interval (ex: 500, 2000, 30)",
        ],
        [
            TextBox("rest_str", state.rest_input),
            "Rest time between reps (ex: 1:30, 2, 90s, or leave blank)",
        ],
        [
            TextBox("rate_cap_str", rate_default),
            "Stroke rate cap in spm (leave blank if open rate)",
        ],
        [
            TextBox("mins_str", str(state.split_minutes)),
            "Average 500m split minutes",
        ],
        [
            TextBox("secs_str", str(state.split_seconds)),
            "Average 500m split seconds",
        ],
        [
            TextBox("target_str", str(state.target_distance)),
            "Target test distance in meters (ex: 2000 or 6000)",
        ],
        [
            TextBox("hr_str", hr_default),
            "Average heart rate in bpm (optional)",
        ],
    ]

    return Page(
        state,
        [
            Header("Concept2 Erg Score Predictor"),
            Table(rows),
            Button("Calculate Prediction", "calculate_score"),
            Button("Graph Test Pieces", "view_graph"),
            Button("Saved History", "view_history"),
        ],
    )


@route
def calculate_score(
    state: State,
    unit: str,
    reps_str: str,
    amount_str: str,
    rest_str: str,
    rate_cap_str: str,
    mins_str: str,
    secs_str: str,
    target_str: str,
    hr_str: str,
) -> Page:
    state.piece_unit = unit

    reps_val = to_int(reps_str, state.reps)
    if reps_val < 1:
        reps_val = 1
    state.reps = reps_val

    amt_val = to_float(amount_str, state.rep_amount)
    if amt_val < 1.0:
        amt_val = 1.0
    state.rep_amount = amt_val

    if state.reps == 1:
        state.rest_input = ""
    else:
        state.rest_input = rest_str.strip()

    state.rate_cap = to_int(rate_cap_str, 0)
    state.split_minutes = to_int(mins_str, state.split_minutes)
    state.split_seconds = to_float(secs_str, state.split_seconds)

    target_val = to_int(target_str, state.target_distance)
    if target_val < 100:
        target_val = 100
    state.target_distance = target_val

    state.heart_rate = to_int(hr_str, 0)

    rest_mins = parse_rest(state.rest_input)
    known_split = (state.split_minutes * 60) + state.split_seconds
    total_meters = state.reps * get_rep_meters(state.piece_unit, state.rep_amount, known_split)
    open_rate = get_open_rate(total_meters)

    pred_split = predict_split(
        known_split,
        state.piece_unit,
        state.reps,
        state.rep_amount,
        rest_mins,
        state.rate_cap,
        state.target_distance,
        state.heart_rate,
    )
    total_sec = pred_split * (state.target_distance / 500.0)

    split_str = format_time(pred_split)
    total_str = format_time(total_sec)
    pred_watts = calc_watts(pred_split)
    known_watts = calc_watts(known_split)

    rate_str = get_rate_note(state.rate_cap, open_rate, known_watts)
    hr_str_out = get_hr_note(state.heart_rate)
    label = make_label(state.piece_unit, state.reps, state.rep_amount, rest_mins, state.rate_cap)

    state.saved_predictions.append(
        Prediction(
            workout_label=label,
            target_distance=state.target_distance,
            predicted_split=split_str,
            total_time=total_str,
            watts=pred_watts,
            rate_note=rate_str,
            hr_note=hr_str_out,
            is_goal_met=False,
        )
    )

    result_rows = [
        [f"{state.target_distance}m", "Target distance"],
        [f"{split_str} /500m", "Predicted open-rate 500m split"],
        [total_str, "Predicted finish time"],
        [f"{pred_watts} W", "Target watts"],
        [rate_str, "Stroke rate info from workout"],
        [hr_str_out, f"Heart rate zone ({label})"],
    ]

    return Page(
        state,
        [
            Header("Prediction Results"),
            Table(result_rows),
            Button("Graph Test Pieces", "view_graph"),
            Button("Weight Adjust", "weight_adjust_page"),
            Button("Saved History", "view_history"),
            Button("Back to Home", "index"),
        ],
    )


@route
def view_graph(state: State) -> Page:
    rest_mins = parse_rest(state.rest_input)
    known_split = (state.split_minutes * 60) + state.split_seconds
    label = make_label(state.piece_unit, state.reps, state.rep_amount, rest_mins, state.rate_cap)
    known_split_str = format_time(known_split)

    distances = get_test_distances(state.target_distance)
    x_labels = []
    watts_list = []
    top_notes = []
    colors = []

    for d in distances:
        p_split = predict_split(
            known_split,
            state.piece_unit,
            state.reps,
            state.rep_amount,
            rest_mins,
            state.rate_cap,
            d,
            state.heart_rate,
        )
        p_watts = calc_watts(p_split)
        p_split_str = format_time(p_split)
        p_total_str = format_time(p_split * (d / 500.0))

        x_labels.append(f"{d}m\n({p_total_str})")
        watts_list.append(p_watts)
        top_notes.append(f"{p_split_str}\n{p_watts}W")

        if d == state.target_distance:
            colors.append("#78BE20")
        else:
            colors.append("#009CDE")

    plt.clf()
    plt.figure(figsize=(8, 4.5))
    bars = plt.bar(x_labels, watts_list, color=colors, edgecolor="#003057")
    plt.ylabel("Predicted Watts")
    plt.xlabel("Test Piece Distance (Total Time)")
    plt.title(f"Predicted Test Curve for {label} @ {known_split_str}/500m")

    i = 0
    for bar in bars:
        h = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + (max(watts_list) * 0.02),
            top_notes[i],
            ha="center",
            fontsize=8,
        )
        i += 1

    plt.ylim(0, max(watts_list) * 1.22)
    plt.tight_layout()

    return Page(
        state,
        [
            Header("Test Piece Predictions Graph"),
            f"Predictions across standard erg test distances based on {label} @ {known_split_str}/500m.",
            MatPlotLibPlot(),
            Button("Back to Home", "index"),
            Button("Weight Adjust", "weight_adjust_page"),
        ],
    )


@route
def weight_adjust_page(state: State) -> Page:
    rows = [
        [
            TextBox("weight_str", str(state.weight_lbs)),
            "Body weight in lbs for Concept2 weight adjustment",
        ],
        [
            CheckBox("use_slides", False),
            "Check if piece was done on slides / dynamic erg",
        ],
    ]

    return Page(
        state,
        [
            Header("Weight Adjustment"),
            Table(rows),
            Button("Calculate Weight Adjusted", "calculate_weight_adjust"),
            Button("Back to Home", "index"),
        ],
    )


@route
def calculate_weight_adjust(state: State, weight_str: str, use_slides: bool) -> Page:
    w_val = to_float(weight_str, state.weight_lbs)
    if w_val < 50.0:
        w_val = 50.0
    state.weight_lbs = w_val

    rest_mins = parse_rest(state.rest_input)
    known_split = (state.split_minutes * 60) + state.split_seconds
    raw_split = predict_split(
        known_split,
        state.piece_unit,
        state.reps,
        state.rep_amount,
        rest_mins,
        state.rate_cap,
        state.target_distance,
        state.heart_rate,
    )

    if use_slides and raw_split > 2.0:
        raw_split = raw_split - 1.5

    wf = (state.weight_lbs / 270.0) ** 0.222
    adj_split = raw_split * wf
    adj_total = adj_split * (state.target_distance / 500.0)
    watts_per_kg = round(calc_watts(raw_split) / (state.weight_lbs / 2.20462), 2)

    rows = [
        [f"{round(wf, 3)}", f"Weight factor at {state.weight_lbs} lbs"],
        [f"{format_time(adj_split)} /500m", "Weight-adjusted 500m split"],
        [format_time(adj_total), f"Weight-adjusted {state.target_distance}m time"],
        [f"{watts_per_kg} W/kg", "Watts per kilogram"],
    ]

    return Page(
        state,
        [
            Header("Weight-Adjusted Score"),
            Table(rows),
            Button("Back to Home", "index"),
        ],
    )


@route
def view_history(state: State) -> Page:
    if not state.saved_predictions:
        return Page(
            state,
            [
                Header("Saved Predictions"),
                "No predictions saved yet.",
                Button("Back to Home", "index"),
            ],
        )

    items = []
    i = 0
    for rec in state.saved_predictions:
        if rec.is_goal_met:
            status = "Goal Met"
        else:
            status = "In Progress"

        items.append(
            f"#{i}: {rec.workout_label} -> {rec.target_distance}m | "
            f"{rec.predicted_split}/500m ({rec.total_time}) | "
            f"{rec.watts}W | {rec.rate_note} | {status}"
        )
        i += 1

    goal_rows = [
        [
            TextBox("goal_idx", "0"),
            "Enter prediction # above to mark that goal as completed",
        ]
    ]

    return Page(
        state,
        [
            Header("Saved Predictions"),
            BulletedList(items),
            Table(goal_rows),
            Button("Mark Goal Met", "mark_goal_met"),
            Button("Clear History", "clear_history"),
            Button("Back to Home", "index"),
        ],
    )


@route
def mark_goal_met(state: State, goal_idx: str) -> Page:
    idx = to_int(goal_idx, -1)
    if 0 <= idx < len(state.saved_predictions):
        state.saved_predictions[idx].is_goal_met = True
    return view_history(state)


@route
def clear_history(state: State) -> Page:
    state.saved_predictions = []
    return view_history(state)


# Unit tests
assert_equal(parse_rest("1:30"), 1.5)
assert_equal(parse_rest("90s"), 1.5)
assert_equal(parse_rest("2"), 2.0)
assert_equal(calc_watts(100.0), 350.0)
assert_equal(make_label("Minutes", 1, 30.0, 0.0, 20), "30min @20spm")
assert_equal(
    format_time(predict_split(105.0, "Meters", 1, 2000.0, 0.0, 20, 2000, 0)),
    "1:40.2",
)

assert_equal(
    calculate_score(
        State("Meters", 1, 2000.0, "", 0, 1, 40.0, 2000, 0, 137.0, []),
        "Meters",
        "6",
        "500",
        "2:00",
        "",
        "1",
        "37.0",
        "3000",
        "",
    ),
    Page(
        State(
            "Meters",
            6,
            500.0,
            "2:00",
            0,
            1,
            37.0,
            3000,
            0,
            137.0,
            [
                Prediction(
                    "6x500m (2:00 r)",
                    3000,
                    "1:40.0",
                    "10:00.0",
                    350.0,
                    "Open rate (~30.6 spm)",
                    "Not tracked",
                    False,
                )
            ],
        ),
        [
            Header("Prediction Results"),
            Table(
                [
                    ["3000m", "Target distance"],
                    ["1:40.0 /500m", "Predicted open-rate 500m split"],
                    ["10:00.0", "Predicted finish time"],
                    ["350.0 W", "Target watts"],
                    ["Open rate (~30.6 spm)", "Stroke rate info from workout"],
                    ["Not tracked", "Heart rate zone (6x500m (2:00 r))"],
                ]
            ),
            Button("Graph Test Pieces", "view_graph"),
            Button("Weight Adjust", "weight_adjust_page"),
            Button("Saved History", "view_history"),
            Button("Back to Home", "index"),
        ],
    ),
)

start_server(State("Meters", 1, 2000.0, "", 0, 1, 40.0, 2000, 0, 137.0, []))