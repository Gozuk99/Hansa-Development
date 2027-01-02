"""Compact, scope-aware dashboard metrics; read-only aggregation of saved game rows."""

from __future__ import annotations

import json
import math

from training.results_schema import EARNED_UPGRADE_ABILITIES

# Three distinct player-count colors, also used by the detailed tier graphs.
PLAYER_COLORS = {"3": "#60a5fa", "4": "#4ade80", "5": "#fb923c"}
METRICS = {
    "upgrades": (
        "Earned upgrades per player",
        "upgrades/player",
        "All five abilities; excludes generated levels and forced lesson actions.",
    ),
    **{
        f"upgrade_{name}": (
            f"{name.title()} upgrades per player",
            "upgrades/player",
            "Independent advances of this ability, divided by player seats.",
        )
        for name in EARNED_UPGRADE_ABILITIES
    },
    "turns": (
        "Average turns to finish",
        "turns/game",
        "Completed games; counts actual player turns, not clicks or rounds.",
    ),
    "paid": (
        "Average paid actions",
        "actions/game",
        "Completed games; a multi-click Move counts as one paid action.",
    ),
    "move": (
        "Movement share",
        "%",
        "Normal Move actions divided by all paid actions in measured completed games.",
    ),
    "pointless": (
        "Pointless normal Moves",
        "%",
        "Verified pointless normal Move workflows divided by normal Move actions.",
    ),
    "conversion": (
        "Move to Claim conversion",
        "%",
        "Immediate claims divided by Moves creating a claimable route.",
    ),
    "east_west": (
        "Earned East–West connections",
        "connections/game",
        "Actual new awards during completed games; pre-existing generated awards are excluded.",
    ),
    "prestige": (
        "Earned special prestige VP",
        "VP/game",
        "Special prestige points acquired during the completed game, excluding generated starting points.",
    ),
    "action_tiles": (
        "Extra-action tiles acquired",
        "tiles/game",
        "Completed Emperor's Favour games only; excludes already owned starting tiles.",
    ),
    "mission_change": (
        "Mission points gained or lost",
        "VP/game",
        "Completed Mission Card games only; changes from the starting mission score.",
    ),
    "claimless_streak": (
        "Longest consecutive turns without a claim",
        "turns/game",
        "Average longest run of fully observed consecutive player turns without any paid route claim.",
    ),
    "all_move_streak": (
        "Longest consecutive all-Move turns",
        "turns/game",
        "Average longest run of fully observed consecutive player turns spent entirely moving.",
    ),
    "floor": (
        "Average last-place score",
        "VP",
        "Average of the lowest final score in each completed game.",
    ),
    "min_score": (
        "Lowest final score",
        "VP",
        "Single lowest final score among every measured player in each batch and table size.",
    ),
    "low_scores": (
        "Players scoring under 10",
        "%",
        "Share of measured player-games with final scores below 10 VP, including endgame scoring.",
    ),
    "end_points": (
        "Ended at 20 points",
        "%",
        "Share of completed games with a 20-point end trigger. Multiple simultaneous triggers count for each reason.",
    ),
    "end_cities": (
        "Ended by full cities",
        "%",
        "Share of completed games ending with the full-city limit, including simultaneous triggers.",
    ),
    "end_markers": (
        "Ended by bonus-marker exhaustion",
        "%",
        "Share of completed games ending with the bonus-marker supply exhausted, including simultaneous triggers.",
    ),
    "plans_per_game": (
        "Completed plans per game",
        "plans/game",
        "Mean converted route plans in completed games with recorded planner telemetry.",
    ),
    "plan_acceptance": (
        "Planning attempts accepted",
        "%",
        "Committed plans divided by planning attempts. Rejected ideas need not be bad gameplay.",
    ),
    "grant_plans": (
        "Extra-action marker plans per game",
        "plans/game",
        "Committed plans using +3 or +4 action bonus markers to carry out a combination.",
    ),
    "recovery_plans": (
        "Recovery plans per game",
        "plans/game",
        "Committed plans finding a claim when pieces are tied up on the board and reserves are empty.",
    ),
    "plan_conversion": (
        "Committed plans completed",
        "%",
        "Converted plans divided by committed plans; uncommitted attempts are not failures.",
    ),
    "plan_abort": (
        "Committed plans aborted",
        "%",
        "Aborted plans divided by committed plans; no committed plans means no measured rate.",
    ),
    "setup": (
        "Upgrade setup in Top-K",
        "%",
        "Scripted Place, Displace, Move, pickup and placement choices ranked within the player's Top-K; excludes single legal choices.",
    ),
    "setup_q1": (
        "Upgrade setup ranked #1",
        "%",
        "Scripted setup choices already ranked first before forcing; excludes single legal choices.",
    ),
    "claim": (
        "Upgrade Claim ranked #1",
        "%",
        "Designated scripted upgrade claims ranked first before forcing; excludes single legal choices.",
    ),
    "loss": (
        "Median training loss",
        "loss",
        "Median reported training loss per batch. Not a standalone measure of playing strength.",
    ),
    "finish": (
        "Recorded completion rate",
        "%",
        "Completed divided by recorded games; discarded retries are not counted.",
    ),
    "tier1win": (
        "Tier 1 win share",
        "%",
        "Completed fixed evaluation games; ties split one win. Same-model tier comparison, not an independent win rate.",
    ),
    "tier1score": (
        "Tier 1 final score",
        "VP/game",
        "Average final VP for Tier 1 seats in completed fixed evaluation games.",
    ),
}
METRIC_GROUPS = {
    "Game pace": ("turns", "paid", "move", "finish", "claimless_streak", "all_move_streak"),
    "Scores": ("floor", "min_score", "low_scores", "tier1win", "tier1score"),
    "Ability upgrades": ("upgrades", *(f"upgrade_{name}" for name in EARNED_UPGRADE_ABILITIES)),
    "Scoring and game endings": (
        "east_west",
        "prestige",
        "action_tiles",
        "mission_change",
        "end_points",
        "end_cities",
        "end_markers",
    ),
    "Movement and planning": (
        "pointless",
        "conversion",
        "plans_per_game",
        "plan_acceptance",
        "plan_conversion",
        "plan_abort",
        "grant_plans",
        "recovery_plans",
    ),
    "Learning diagnostics": ("setup", "setup_q1", "claim", "loss"),
}
TRAINING_ONLY = {"setup", "setup_q1", "claim", "loss"}
EVALUATION_ONLY = {"tier1win", "tier1score"}


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _list(value):
    try:
        result = json.loads(value or "[]")
    except (TypeError, ValueError):
        return []
    return result if isinstance(result, list) else []


def earned_upgrade_values(row, player_count, tiers):
    """Same verified telemetry validity for compact and detailed charts."""
    values = _list(row.get("earned_upgrades_by_seat"))
    if (
        player_count in (3, 4, 5)
        and len(values) == len(tiers) == player_count
        and all(
            isinstance(seat, list)
            and len(seat) == len(EARNED_UPGRADE_ABILITIES)
            and all(type(value) is int and value >= 0 for value in seat)
            for seat in values
        )
        and all(type(tier) is int and 1 <= tier <= 5 for tier in tiers)
    ):
        return values
    return None


def record_overview(records, row, interpreted, completed, turn_count):
    """Aggregate matched numerators/denominators, never substituting missing data with zero."""
    batch = _number(row.get("batch#"))
    players = _number(row.get("player_count"))
    if batch is None or batch < 0 or not batch.is_integer() or players not in (3, 4, 5):
        return
    players = int(players)
    source = interpreted.run_type
    if source == "training":
        stage = interpreted.run.removeprefix("training_").removesuffix("_zero_epsilon")
        suite = 0
    else:
        stage = "fresh" if interpreted.evaluation_set == "fresh" else "standard"
        recorded_suite = _number(row.get("evaluation_suite_version"))
        suite = 1 if recorded_suite is None else int(recorded_suite)
    raw_supply = row.get("bonus_marker_supply_mode")
    supply = {
        "standard": "standard",
        "default": "standard",
        "random_mix": "mixed",
        "mixed": "mixed",
        "full_promo": "all_promos",
        "all_promos": "all_promos",
    }.get(raw_supply, "unknown")
    mode = str(row.get("adaptive_goal_mode") or "").strip().lower()
    mode = mode if mode in ("teacher", "learned", "off", "fallback") else "unknown"
    key = (
        source,
        stage,
        str(row.get("map") or "unknown"),
        str(players),
        int(batch),
        suite,
        supply,
        mode,
    )
    entry = records.setdefault(key, {"recorded": 0, "completed": 0, "metrics": {}, "losses": []})
    entry["recorded"] += 1
    entry["completed"] += int(completed)

    def add(metric, numerator, denominator, samples=1):
        if numerator is None or denominator is None or denominator <= 0:
            return
        target = entry["metrics"].setdefault(metric, [0, 0, 0])
        target[0] += numerator
        target[1] += denominator
        target[2] += samples

    add("finish", int(completed), 1)
    if not completed:
        return
    add("turns", turn_count, 1)
    paid = _number(row.get("spent_action_count"))
    move = _number(row.get("move_action_count"))
    add("paid", paid, 1)
    add("move", move, paid)
    pointless = _number(row.get("pointless_normal_move_workflows"))
    if pointless is None:
        combined = _number(row.get("pointless_move_workflows"))
        permanent = _number(row.get("pointless_move_any2_workflows"))
        if combined is not None and permanent is not None and 0 <= permanent <= combined:
            pointless = combined - permanent
    add("pointless", pointless, move)
    add(
        "conversion",
        _number(row.get("move_claim_conversions")),
        _number(row.get("moves_creating_claimable_route")),
    )
    ew = _number(row.get("earned_east_west_awards"))
    add("east_west", ew if ew is not None and 0 <= ew <= 3 else None, 1)
    add("prestige", _number(row.get("earned_prestige_points")), 1)
    if str(row.get("emperors_favour_enabled", "")).lower() in ("true", "1"):
        add("action_tiles", _number(row.get("earned_action_tiles")), 1)
    add("mission_change", _number(row.get("mission_points_change")), 1)
    observed = _number(row.get("observed_full_player_turns"))
    for key, field in (
        ("claimless_streak", "longest_claimless_player_turn_streak"),
        ("all_move_streak", "longest_all_move_player_turn_streak"),
    ):
        value = _number(row.get(field))
        if observed is not None and value is not None and 0 <= value <= observed:
            add(key, value, 1)
    scores = [_number(value) for value in _list(row.get("final_player_scores"))]
    if len(scores) == players and all(value is not None for value in scores):
        floor = min(scores)
        add("floor", floor, 1)
        add("low_scores", sum(value < 10 for value in scores), players)
        # A minimum cannot be reconstructed by averaging group minima.
        minimum = entry.get("min_score")
        entry["min_score"] = [
            floor if minimum is None else min(floor, minimum[0]),
            1 if minimum is None else minimum[1] + 1,
        ]
    triggers = str(row.get("completion_reason") or "").split("+")
    known_triggers = {"20_points", "full_cities", "bonus_markers_exhausted"}
    if set(triggers) <= known_triggers:
        for metric, trigger in (
            ("end_points", "20_points"),
            ("end_cities", "full_cities"),
            ("end_markers", "bonus_markers_exhausted"),
        ):
            add(metric, int(trigger in triggers), 1)
    if str(row.get("route_planning_enabled") or "").lower() in ("true", "1"):
        committed = _number(row.get("route_plans_committed"))
        converted = _number(row.get("route_plans_converted"))
        aborted = _number(row.get("route_plans_aborted"))
        attempts = _number(row.get("route_plan_attempts"))
        if committed is not None and committed >= 0:
            if attempts is not None and 0 <= committed <= attempts:
                add("plan_acceptance", committed, attempts)
            for metric, field in (
                ("grant_plans", "strategic_grant_plans"),
                ("recovery_plans", "strategic_recovery_plans"),
            ):
                value = _number(row.get(field))
                if value is not None and 0 <= value <= committed:
                    add(metric, value, 1)
            if converted is not None and 0 <= converted <= committed:
                add("plans_per_game", converted, 1)
                add("plan_conversion", converted, committed)
            if aborted is not None and 0 <= aborted <= committed:
                add("plan_abort", aborted, committed)
    tiers = _list(row.get("tier_to_seat_assignments"))
    upgrades = earned_upgrade_values(row, players, tiers)
    if upgrades is not None:
        totals = [sum(ability) for ability in zip(*upgrades, strict=True)]
        add("upgrades", sum(totals), players)
        for ability, total in zip(EARNED_UPGRADE_ABILITIES, totals, strict=True):
            add(f"upgrade_{ability}", total, players)
    if source == "training":
        loss = _number(row.get("latest_loss"))
        if loss is not None:
            entry["losses"].append(loss)
        if "upgrade_demo_" in interpreted.scenario:
            for rank in _list(row.get("upgrade_demonstration_rankings")):
                if (
                    not isinstance(rank, dict)
                    or rank.get("route_planned")
                    or rank.get("adaptive_goal_source")
                ):
                    continue
                legal = _number(rank.get("legal_group_count"))
                position = _number(rank.get("model_rank"))
                if legal is None or position is None or legal <= 1 or not 1 <= position <= legal:
                    continue
                if rank.get("is_goal_claim") is True:
                    add("claim", int(position == 1), 1)
                if (
                    rank.get("action_category")
                    in {"place", "displace", "move", "move_pickup", "move_placement"}
                    and type(rank.get("top_k_eligible")) is bool
                ):
                    add("setup", int(rank["top_k_eligible"]), 1)
                    add("setup_q1", int(position == 1), 1)
    elif tiers.count(1) == 1 and len(tiers) == players:
        winners = _list(row.get("winner_tier"))
        if (
            winners
            and all(type(tier) is int and tier in tiers for tier in winners)
            and len(set(winners)) == len(winners)
        ):
            add("tier1win", (1 / len(winners)) if 1 in winners else 0, 1)
        scores = _list(row.get("final_player_scores"))
        if len(scores) == players:
            add("tier1score", _number(scores[tiers.index(1)]), 1)


def overview_records(records, current_versions):
    return [
        {
            "source": source,
            "stage": stage,
            "map": map_num,
            "players": players,
            "batch": batch,
            "supply": supply,
            "mode": mode,
            **entry,
        }
        for (source, stage, map_num, players, batch, suite, supply, mode), entry in sorted(
            records.items()
        )
        if source == "training" or suite == current_versions.get(stage, suite)
    ]


def overview_html(counts):
    records = overview_records(
        counts["overview_batches"],
        {
            "fresh": counts["current_fresh_evaluation_suite_version"],
            "standard": counts["current_evaluation_suite_version"],
        },
    )
    metric_indexes = {key: index for index, key in enumerate(METRICS)}
    for record in records:
        record["metrics"] = {metric_indexes[key]: value for key, value in record["metrics"].items()}
    data = json.dumps(
        {
            "records": records,
            "metricIndexes": metric_indexes,
            "metrics": METRICS,
            "metricGroups": METRIC_GROUPS,
            "colors": PLAYER_COLORS,
            "trainingOnly": sorted(TRAINING_ONLY),
            "evaluationOnly": sorted(EVALUATION_ONLY),
            "mixed": counts.get("representation", {}).get("mixed", False),
        },
        separators=(",", ":"),
    ).replace("</", "<\\/")
    return f"""<section class="card overview" id="primary-dashboard">
      <h2>Batch trends</h2>
      <div class="overview-controls">
      <label>Games <select data-overview-source><option value="training">Training</option><option value="evaluation">Fixed evaluation</option></select></label>
      <label>Starting stage <select data-overview-stage><option value="fresh">Fresh</option></select></label>
      <label>Map <select data-overview-map><option value="all">All maps</option><option value="1">Map 1</option><option value="2">Map 2</option><option value="3">Map 3</option></select></label>
      <label>Players <select data-overview-players><option value="all">3P / 4P / 5P</option><option value="3">3 players</option><option value="4">4 players</option><option value="5">5 players</option></select></label>
      <label>Bonus markers <select data-overview-supply><option value="all">All pools</option><option value="standard">Standard only</option><option value="promo">Any promo</option><option value="mixed">Mixed</option><option value="all_promos">All promo</option><option value="unknown">Unknown (older rows)</option></select></label>
      <label>Coach <select data-overview-mode><option value="all">All modes</option><option value="teacher">Teacher</option><option value="learned">Learned</option><option value="off">Off</option><option value="fallback">Fallback</option><option value="unknown">Unknown</option></select></label>
      <label>Y-axis <select data-overview-range><option value="fit">Fit data</option><option value="zero">From zero</option></select></label>
      <label>Show <select data-overview-metric><option value="upgrades">Earned upgrades per player</option></select></label>
      </div>
      <script type="application/json" data-overview-data>{data}</script>
      <div data-overview-summary></div><div data-overview-chart></div>
      <p class="hint">Fresh training includes prepared openings; forced upgrades are excluded from earned counts.</p>
      <p class="hint">Each dot is one batch. Dashed lines show the straight trend after two or more batches. Hover for sample counts; missing data is not zero.</p>
      </section>"""


OVERVIEW_SCRIPT = r"""
const overviewEscape = value => String(value).replaceAll('&','&amp;').replaceAll('<','&lt;')
  .replaceAll('>','&gt;').replaceAll('"','&quot;').replaceAll("'",'&#39;');
// Fit to every measured point and the displayed trend; never discard outliers.
function overviewAxis(values, {zero = false, percent = false} = {}) {
  const low = Math.min(...values), high = Math.max(...values);
  const padding = high === low ? Math.max(Math.abs(high) * .04, .02) : (high-low)*.08;
  let minimum = low-padding, maximum = high+padding;
  if (low >= 0) minimum = Math.max(0, minimum);
  if (zero) { minimum = Math.min(0, minimum); maximum = Math.max(0, maximum); }
  if (percent && low >= 0 && high <= 100) {
    maximum = Math.min(100, maximum);
    if (zero) maximum = 100;
  }
  const rough = (maximum-minimum)/5;
  const magnitude = 10 ** Math.floor(Math.log10(Math.max(rough, 1e-12)));
  const normalized = rough/magnitude;
  const step = (normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 2.5 ? 2.5 : normalized <= 5 ? 5 : 10)*magnitude;
  minimum = Math.floor(minimum/step + 1e-9)*step;
  maximum = Math.ceil(maximum/step - 1e-9)*step;
  if (percent && low >= 0 && high <= 100) maximum = Math.min(100,maximum);
  const digits = Math.min(10, Math.max(2, -Math.floor(Math.log10(step)) + (step/magnitude === 2.5 ? 1 : 0)));
  const ticks = [];
  for (let tick=minimum; tick <= maximum+step*1e-8; tick+=step) ticks.push(Math.abs(tick)<step*1e-8 ? 0 : tick);
  if (maximum-ticks.at(-1)>step*1e-8) ticks.push(maximum);
  return {minimum, maximum, ticks, digits};
}
function renderOverview(container) {
  const data = JSON.parse(container.querySelector('[data-overview-data]').textContent);
  const get = key => container.querySelector(`[data-overview-${key}]`);
  const source = get('source').value;
  const populate = (select, pairs, fallback) => {
    const previous = select.value;
    select.innerHTML = pairs.map(([value, title]) => `<option value="${overviewEscape(value)}">${overviewEscape(title)}</option>`).join('');
    select.value = pairs.some(([value]) => value === previous) ? previous : fallback;
  };
  populate(get('stage'), source === 'training'
    ? [['fresh','Fresh'],['early','Early'],['mid','Mid'],['late','Late'],['end','End'],['all','All stages (mixed)']]
    : [['fresh','Fresh'],['standard','Mid / late / end']], 'fresh');
  const priorMetric = get('metric').value;
  const allowed = key => source === 'training' ? !data.evaluationOnly.includes(key) : !data.trainingOnly.includes(key);
  get('metric').innerHTML = Object.entries(data.metricGroups).map(([group,keys]) => {
    const options = keys.filter(allowed).map(key => `<option value="${key}">${overviewEscape(data.metrics[key][0])}</option>`).join('');
    return options ? `<optgroup label="${overviewEscape(group)}">${options}</optgroup>` : '';
  }).join('');
  get('metric').value = allowed(priorMetric) && data.metrics[priorMetric] ? priorMetric : 'upgrades';
  const stage = get('stage').value, map = get('map').value, players = get('players').value;
  const metric = get('metric').value, supply = get('supply').value, mode = get('mode').value;
  const rows = data.records.filter(row => row.source === source && (stage === 'all' || stage === row.stage)
    && (map === 'all' || map === row.map) && (players === 'all' || players === row.players)
    && (supply === 'all' || supply === row.supply || (supply === 'promo' && ['mixed','all_promos'].includes(row.supply)))
    && (mode === 'all' || mode === row.mode));
  const batches = [...new Set(rows.map(row => row.batch))].sort((a,b) => a-b);
  const summarize = (entries, key) => {
    if (key === 'min_score') {
      const measured = entries.filter(row => row.min_score);
      const samples = measured.reduce((sum,row) => sum+row.min_score[1],0);
      return samples ? {value:Math.min(...measured.map(row=>row.min_score[0])),samples,denominator:samples} : null;
    }
    if (key === 'loss') {
      const values = entries.flatMap(row => row.losses).sort((a,b) => a-b), n = values.length;
      return n ? {value:(values[Math.floor((n-1)/2)]+values[Math.floor(n/2)])/2, samples:n, denominator:n} : null;
    }
    const [num,den,samples] = entries.reduce((sum,row) => sum.map((n,i) => n + (row.metrics[data.metricIndexes[key]]?.[i] || 0)), [0,0,0]);
    return den > 0 ? {value:num/den*(data.metrics[key][1] === '%' ? 100 : 1), samples, denominator:den} : null;
  };
  const format = (point,key) => point === null ? '—' : point.value.toFixed(2) + (data.metrics[key][1] === '%' ? '%' : '');
  const last = batches.at(-1);
  const latest = rows.filter(row => row.batch === last);
  const completed = latest.reduce((sum,row) => sum + row.completed,0), recorded = latest.reduce((sum,row) => sum + row.recorded,0);
  const summary = last === undefined ? '<p class="hint">No recorded games for this selection.</p>'
    : `<h3>Batch ${last} · ${completed}/${recorded} recorded games completed</h3><div class="statistics">`
    + ['turns','paid','move','upgrades','floor','min_score',...(source === 'evaluation' ? ['tier1win'] : [])].map(key =>
      `<div><strong>${overviewEscape(data.metrics[key][0])}</strong><span>${format(summarize(latest,key),key)}</span></div>`).join('') + '</div>';
  get('summary').innerHTML = summary;
  const rowsBySizeBatch = new Map();
  for(const row of rows) {const key=`${row.players}|${row.batch}`; if(!rowsBySizeBatch.has(key)) rowsBySizeBatch.set(key,[]); rowsBySizeBatch.get(key).push(row);}
  const series = Object.keys(data.colors).filter(n => players === 'all' || players === n).map(n => ({n,color:data.colors[n],points:batches.map(batch => ({batch,result:summarize(rowsBySizeBatch.get(`${n}|${batch}`)||[],metric)}))}));
  const fit = points => {
    const known = points.filter(p => p.result !== null);
    if (known.length < 2 || data.mixed) return [];
    const mx = known.reduce((s,p)=>s+p.batch,0)/known.length, my = known.reduce((s,p)=>s+p.result.value,0)/known.length;
    const variance = known.reduce((s,p)=>s+(p.batch-mx)**2,0);
    if (!variance) return [];
    const slope = known.reduce((s,p)=>s+(p.batch-mx)*(p.result.value-my),0)/variance;
    return [known[0].batch,known.at(-1).batch].map(batch=>[batch,my+slope*(batch-mx)]);
  };
  const values = series.flatMap(s => s.points.filter(p=>p.result!==null).map(p=>p.result.value));
  const [title, unit, description] = data.metrics[metric];
  const heading = `<h3>${overviewEscape(title)}</h3><p class="hint">${overviewEscape(description)}</p>`;
  if (!values.length) { get('chart').innerHTML = heading+'<p>No measured data for this metric and selection.</p>'; return; }
  for (const s of series) s.trend=fit(s.points);
  const scale = [...values,...series.flatMap(s=>s.trend.map(p=>p[1]))];
  const axis=overviewAxis(scale,{zero:get('range').value==='zero',percent:unit==='%'});
  const min=axis.minimum,max=axis.maximum;
  const width=1000,height=285,left=65,right=970,top=15,bottom=230;
  const x=batch=>left+(right-left)*(batch-batches[0])/Math.max(1,batches.at(-1)-batches[0]);
  const y=value=>bottom-(bottom-top)*(value-min)/(max-min);
  const grid=axis.ticks.map(v=>{const yy=y(v); return `<line x1="${left}" x2="${right}" y1="${yy}" y2="${yy}" class="svg-grid"/><text x="${left-7}" text-anchor="end" y="${yy+4}">${v.toFixed(axis.digits)}</text>`;});
  [...new Set([0,1,2,3,4,5].map(i=>Math.round(i*(batches.length-1)/5)))].forEach(i=>grid.push(`<text x="${x(batches[i])}" y="252" text-anchor="middle">${batches[i]}</text>`));
  const plots=[], legend=[];
  for (const s of series) {
    const known=s.points.filter(p=>p.result!==null), lastPoint=known.at(-1);
    legend.push(`<span style="color:${s.color}">${s.n}P: ${lastPoint?format(lastPoint.result,metric)+` (batch ${lastPoint.batch}; ${lastPoint.result.samples} measured)`:'—'}</span>`);
    if (s.trend.length) {const [[a,av],[b,bv]]=s.trend;plots.push(`<line data-trend="${s.n}" x1="${x(a)}" y1="${y(av)}" x2="${x(b)}" y2="${y(bv)}" stroke="${s.color}" stroke-width="2" stroke-dasharray="8 5"/>`);}
    let continuation=false;
    const path=s.points.map(p=>{if(!p.result){continuation=false;return '';}const cmd=continuation?'L':'M';continuation=true;return `${cmd}${x(p.batch)},${y(p.result.value)}`;}).join(' ');
    plots.push(`<path d="${path}" fill="none" stroke="${s.color}" stroke-width="2"/>`);
    known.forEach(p=>plots.push(`<circle data-overview-point="${s.n}" cx="${x(p.batch)}" cy="${y(p.result.value)}" r="4" fill="${s.color}"><title>Batch ${p.batch} · ${s.n}P: ${format(p.result,metric)} ${unit==='%'?'':overviewEscape(unit)} (${p.result.samples} measured ${['setup','setup_q1','claim'].includes(metric)?'choices':'games'}; denominator ${p.result.denominator})</title></circle>`));
  }
  get('chart').innerHTML=heading+`<p class="hint">Y-axis: ${min.toFixed(axis.digits)}–${max.toFixed(axis.digits)} (${get('range').value==='zero'?'from zero':'fitted; may not start at zero'}).</p><p class="tier-legend">${legend.join(' · ')}</p><svg class="tier-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${overviewEscape(title)}">${grid.join('')}${plots.join('')}<text x="517" y="272" text-anchor="middle">Batch</text></svg>`+(data.mixed?'<p class="hint">Mixed history: straight trends disabled across incompatible reward/model versions.</p>':'');
}
document.querySelectorAll('.overview').forEach(container => {
  const update=()=>renderOverview(container);
  ['source','stage','map','players','supply','mode','metric','range'].forEach(key=>container.querySelector(`[data-overview-${key}]`).addEventListener('change',update));
  update();
});
document.querySelectorAll('[data-tier-scope]').forEach(selector=>{
  const update=()=>selector.closest('.tier-scope').querySelectorAll('[data-tier-view]').forEach(view=>view.hidden=view.dataset.tierView!==selector.value);
  selector.addEventListener('change',update);update();
});
"""  # noqa: E501 - JavaScript follows JavaScript formatting conventions.
