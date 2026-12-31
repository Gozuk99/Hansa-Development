"""Create a compact HTML dashboard from curriculum-training CSV results."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import statistics
import sys
import webbrowser
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.current_model import WIDE_RESULTS_PATH, verify_default_results  # noqa: E402
from training.results_schema import (  # noqa: E402
    EARNED_UPGRADE_ABILITIES,
    interpret_results_row,
    maturity_from_stage_name,
)

from tools.training_chart_overview import (  # noqa: E402
    OVERVIEW_SCRIPT,
    PLAYER_COLORS,
    earned_upgrade_values,
    overview_html,
    record_overview,
)

DEFAULT_INPUT = WIDE_RESULTS_PATH
DEFAULT_OUTPUT = WIDE_RESULTS_PATH.with_name("results_chart.html")
CHART_COLUMNS = (("latest_loss", "Latest training loss"),)
COLORS = {"training": "#2563eb", "evaluation": "#f97316"}
NORMAL_MOVE_CAPACITY_FIELDS = tuple(
    [f"normal_move_effective_capacity_{capacity}_moves" for capacity in range(1, 6)]
    + [
        f"normal_move_capacity_{capacity}_moved_{pieces_moved}"
        for capacity in range(1, 6)
        for pieces_moved in range(1, capacity + 1)
    ]
)
MOVEMENT_COUNT_FIELDS = (
    "move_action_count",
    "spent_action_count",
    "pointless_move_workflows",
    "pointless_normal_move_workflows",
    "pointless_move_any2_workflows",
    "immediate_one_piece_q_undos",
    "repeated_move_penalties",
    "all_move_turn_penalties",
    "moves_creating_claimable_route",
    "move_claim_conversions",
    "move_claim_reward_awarded",
    "move_claim_reward_blocked_already_claimable",
    "consecutive_move1_pairs",
    "consecutive_move1_pairs_with_multiple_available",
    "consecutive_move1_pairs_move2_capacity",
    "consecutive_move1_pairs_move3_capacity",
    "consecutive_move1_pairs_move4_capacity",
    "consecutive_move1_pairs_move5_capacity",
    "avoidable_extra_move_actions",
    "normal_move_nominal_capacity_total",
    "normal_move_movable_pieces_available_total",
    "normal_move_effective_capacity_total",
    "normal_move_pieces_moved_total",
    "normal_move_unused_capacity_total",
    "single_piece_moves",
    "single_piece_moves_with_multiple_available",
    "single_piece_moves_creating_claimable_route",
    "single_piece_move_claim_conversions",
    "full_effective_capacity_moves",
    "under_effective_capacity_moves",
    *NORMAL_MOVE_CAPACITY_FIELDS,
)
TRAINING_MOVEMENT_DIAGNOSTIC_FIELDS = {
    "case_a_family_ranking_q1_pickup_fraction": "case_a_family_ranking_samples",
    "move_continuation_q1_pickup_fraction": "move_continuation_family_ranking_samples",
    "move1_scaffold_best_pickup_minus_best_placement_mean": "move1_scaffold_mask_states",
    **{
        f"move_pickup_ranking_holding_{depth}_q1_pickup_fraction": (
            f"move_pickup_ranking_holding_{depth}_samples"
        )
        for depth in range(1, 5)
    },
    **{
        f"move_pickup_ranking_holding_{depth}_best_pickup_minus_best_placement_gap_mean": (
            f"move_pickup_ranking_holding_{depth}_samples"
        )
        for depth in range(2, 5)
    },
    **{
        f"move_pickup_ranking_holding_{depth}_all_pickups_above_all_placements_fraction": (
            f"move_pickup_ranking_holding_{depth}_samples"
        )
        for depth in range(1, 5)
    },
    "move_pickup_ranking_holding_1_worst_pickup_minus_best_placement_gap_mean": (
        "move_pickup_ranking_holding_1_samples"
    ),
    "move_pickup_ranking_holding_1_margin_satisfied_fraction": (
        "move_pickup_ranking_holding_1_samples"
    ),
    **{
        f"move_pickup_ranking_holding_{depth}_strict_worst_pickup_minus_best_placement_gap_mean": (
            f"move_pickup_ranking_holding_{depth}_samples"
        )
        for depth in range(2, 5)
    },
    **{
        f"move_pickup_ranking_holding_{depth}_strict_margin_satisfied_fraction": (
            f"move_pickup_ranking_holding_{depth}_samples"
        )
        for depth in range(2, 5)
    },
    "q_primary_grad_norm_preclip": None,
    "q_primary_grad_clip_scale": None,
    "q_primary_grad_norm_postclip": None,
    "move_ranking_grad_norm_preclip": None,
    "move_ranking_grad_clip_scale": None,
    "move_ranking_grad_norm_postclip": None,
    "q_primary_move_ranking_grad_cosine": None,
    "q_combined_grad_norm_after_independent_clip": None,
}


def _chart_ceiling(value, interval, *, minimum, maximum=None):
    ceiling = max(minimum, (math.floor(value / interval) + 1) * interval)
    return min(ceiling, maximum) if maximum is not None else ceiling


DASHBOARD_SCRIPT = r"""
document.querySelectorAll('.chart').forEach(section => {
  const canvas = section.querySelector('canvas');
  const context = canvas.getContext('2d');
  const tooltip = section.querySelector('.tooltip');
  const data = JSON.parse(section.dataset.series);
  const state = {log: true, focus: true, left: 0, right: 1, plotted: []};
  const MAX_VISIBLE_GROUPS = 750;

  const percentile = (values, fraction) => {
    const sorted = [...values].sort((a, b) => a - b);
    if (!sorted.length) return null;
    const position = (sorted.length - 1) * fraction;
    const lower = Math.floor(position), upper = Math.min(lower + 1, sorted.length - 1);
    return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
  };
  const format = value => value.toLocaleString(undefined, {maximumFractionDigits: 2});
  const aggregate = points => {
    if (points.length <= MAX_VISIBLE_GROUPS) {
      return points.map(point => ({
        game: point[0], value: point[1], minimum: point[1], maximum: point[1],
        firstGame: point[0], lastGame: point[0], count: 1,
      }));
    }
    const groupSize = Math.ceil(points.length / MAX_VISIBLE_GROUPS);
    const groups = [];
    for (let start = 0; start < points.length; start += groupSize) {
      const chunk = points.slice(start, start + groupSize);
      const values = chunk.map(point => point[1]);
      groups.push({
        game: (chunk[0][0] + chunk[chunk.length - 1][0]) / 2,
        value: values.reduce((total, value) => total + value, 0) / values.length,
        minimum: Math.min(...values), maximum: Math.max(...values),
        firstGame: chunk[0][0], lastGame: chunk[chunk.length - 1][0], count: chunk.length,
      });
    }
    return groups;
  };

  function draw() {
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth, height = 390;
    if (width <= 0) return;
    canvas.width = width * ratio; canvas.height = height * ratio;
    canvas.style.height = `${height}px`; context.setTransform(ratio, 0, 0, ratio, 0, 0);
    const margin = {left: 68, right: 20, top: 18, bottom: 38};
    const all = [...data.training, ...data.evaluation];
    const fullMinX = Math.min(...all.map(point => point[0]));
    const fullMaxX = Math.max(...all.map(point => point[0]));
    const span = fullMaxX - fullMinX || 1;
    const minX = fullMinX + span * state.left, maxX = fullMinX + span * state.right;
    const visible = all.filter(point => point[0] >= minX && point[0] <= maxX);
    const rawValues = visible.map(point => point[1]);
    const positiveValues = rawValues.filter(value => value > 0);
    if (!rawValues.length) return;
    const cap = state.focus ? percentile(rawValues, .95) : Math.max(...rawValues);
    const floor = Math.max(
      positiveValues.length ? (state.focus ? percentile(positiveValues, .05) : Math.min(...positiveValues)) : 1e-9, 1e-9
    );
    const transform = value => state.log ? Math.log10(Math.max(value, floor)) : value;
    const minY = state.log ? transform(floor) : Math.min(0, ...rawValues);
    const maxY = transform(cap) === minY ? minY + 1 : transform(cap);
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;
    const px = x => margin.left + (x - minX) / (maxX - minX || 1) * plotWidth;
    const pyTransformed = y => margin.top + (maxY - y) / (maxY - minY) * plotHeight;
    const py = y => pyTransformed(transform(Math.max(floor, Math.min(y, cap))));

    context.clearRect(0, 0, width, height);
    context.strokeStyle = '#334155'; context.fillStyle = '#cbd5e1'; context.font = '12px system-ui';
    for (let tick = 0; tick <= 5; tick++) {
      const y = margin.top + plotHeight * tick / 5;
      const transformed = maxY - (maxY - minY) * tick / 5;
      const label = state.log ? 10 ** transformed : transformed;
      context.beginPath(); context.moveTo(margin.left, y); context.lineTo(width-margin.right, y);
      context.stroke(); context.fillText(format(label), 4, y + 4);
    }
    context.fillText(`game ${Math.round(minX)}`, margin.left, height - 10);
    context.fillText(`game ${Math.round(maxX)}`, width - 92, height - 10);
    state.plotted = [];

    const drawSeries = (name, points, color) => {
      const rawShown = points.filter(point => point[0] >= minX && point[0] <= maxX);
      const shown = aggregate(rawShown);
      if (shown.some(point => point.count > 1)) {
        context.fillStyle = color + '18'; context.beginPath();
        shown.forEach((point, index) => {
          const x = px(point.game), y = py(point.maximum);
          index ? context.lineTo(x, y) : context.moveTo(x, y);
        });
        [...shown].reverse().forEach(point => context.lineTo(px(point.game), py(point.minimum)));
        context.closePath(); context.fill();
      }
      context.strokeStyle = color; context.lineWidth = 1.5; context.beginPath();
      shown.forEach((point, index) => {
        const x = px(point.game), y = py(point.value);
        index ? context.lineTo(x, y) : context.moveTo(x, y);
      });
      context.stroke();
      shown.forEach(point => {
        const x = px(point.game), y = py(point.value);
        const outlier = point.maximum > cap || point.minimum < floor;
        context.fillStyle = outlier ? '#dc2626' : color;
        context.beginPath(); context.arc(x, y, outlier ? 4 : 2.5, 0, Math.PI * 2); context.fill();
        state.plotted.push({...point, x, y, name, outlier});
      });
      if (name === 'training' && rawShown.length > 2) {
        context.strokeStyle = '#16a34a'; context.lineWidth = 2; context.beginPath();
        aggregate(data.median.filter(point => point[0] >= minX && point[0] <= maxX))
          .forEach((point, index) => {
          const x = px(point.game), y = py(point.value);
          index ? context.lineTo(x, y) : context.moveTo(x, y);
        });
        context.stroke();
      }
    };
    drawSeries('training', data.training, '#2563eb');
    drawSeries('evaluation', data.evaluation, '#f97316');
    const trendPoints = data.training.filter(point => point[1] > 0);
    if (trendPoints.length > 1) {
      const transformed = trendPoints.map(point => [point[0], transform(point[1])]);
      const meanX = transformed.reduce((total, point) => total + point[0], 0) / transformed.length;
      const meanY = transformed.reduce((total, point) => total + point[1], 0) / transformed.length;
      const denominator = transformed.reduce((total, point) => total + (point[0] - meanX) ** 2, 0);
      const slope = denominator ? transformed.reduce(
        (total, point) => total + (point[0] - meanX) * (point[1] - meanY), 0
      ) / denominator : 0;
      const intercept = meanY - slope * meanX;
      const startX = Math.max(minX, transformed[0][0]);
      const endX = Math.min(maxX, transformed[transformed.length - 1][0]);
      const trendY = x => Math.max(minY, Math.min(maxY, intercept + slope * x));
      context.strokeStyle = '#7c3aed'; context.lineWidth = 3; context.setLineDash([9, 6]);
      context.beginPath(); context.moveTo(px(startX), pyTransformed(trendY(startX)));
      context.lineTo(px(endX), pyTransformed(trendY(endX))); context.stroke();
      context.setLineDash([]);
    }
  }

  section.querySelector('[data-action="scale"]').onclick = event => {
    state.log = !state.log; event.target.textContent = `Scale: ${state.log ? 'log' : 'linear'}`; draw();
  };
  section.querySelector('[data-action="focus"]').onclick = event => {
    state.focus = !state.focus;
    event.target.textContent = `Range: ${state.focus ? 'focus 95%' : 'all values'}`; draw();
  };
  section.querySelector('[data-action="reset"]').onclick = () => {
    state.left = 0; state.right = 1; draw();
  };
  canvas.addEventListener('wheel', event => {
    event.preventDefault();
    const position = event.offsetX / canvas.clientWidth;
    const factor = event.deltaY < 0 ? .8 : 1.25;
    const span = Math.min(1, (state.right - state.left) * factor);
    const center = state.left + (state.right - state.left) * position;
    state.left = Math.max(0, Math.min(1 - span, center - span * position));
    state.right = state.left + span; draw();
  }, {passive: false});
  canvas.addEventListener('mousemove', event => {
    let nearest = null, distance = 12;
    state.plotted.forEach(point => {
      const candidate = Math.hypot(point.x - event.offsetX, point.y - event.offsetY);
      if (candidate < distance) { nearest = point; distance = candidate; }
    });
    if (!nearest) { tooltip.hidden = true; return; }
    tooltip.hidden = false; tooltip.style.left = `${event.offsetX + 14}px`;
    tooltip.style.top = `${event.offsetY + 14}px`;
    const games = nearest.count === 1 ? `Game ${format(nearest.firstGame)}`
      : `Games ${format(nearest.firstGame)}–${format(nearest.lastGame)}`;
    tooltip.textContent = nearest.count === 1
      ? `${games}: ${format(nearest.value)}${nearest.outlier ? ' (outside focused range)' : ''}`
      : `${games}: average ${format(nearest.value)}, minimum ${format(nearest.minimum)}, `
        + `maximum ${format(nearest.maximum)} (${format(nearest.count)} games)`;
  });
  canvas.addEventListener('mouseleave', () => { tooltip.hidden = true; });
  new ResizeObserver(draw).observe(canvas); draw();
});
const evaluationEscape = value => String(value)
  .replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
  .replaceAll('"', '&quot;').replaceAll("'", '&#39;');
const evaluationRolling = (values, window = 10) => values.map((_value, index) => {
  const current = values.slice(Math.max(0, index - window + 1), index + 1)
    .filter(Number.isFinite);
  return current.length ? current.reduce((total, value) => total + value, 0) / current.length : null;
});
const evaluationCounterAdd = (target, source) => Object.entries(source).forEach(([key, value]) => {
  target[key] = (target[key] || 0) + value;
});
const emptyEvaluationBatch = batch => ({
  batch, games: 0, completed: 0, random: 0, actions: 0, allActions: 0, timeouts: 0,
  lossTotal: 0, lossGames: 0, expected: 0, turnTotal: 0, turnGames: 0,
  tierGames: {}, tierWins: {}, tierScore: {},
  tierScoreGames: {}, failureReasons: {}, movementTotals: {}, movementGames: {},
});
const emptyReadinessBatch = batch => ({
  batch, weightedTotals: {}, sampleTotals: {},
});
function filteredEvaluationBatches(records, map, players) {
  const batches = new Map();
  records.filter(record => (map === 'all' || record.map === map)
    && (players === 'all' || record.players === players)).forEach(record => {
    const target = batches.get(record.batch) || emptyEvaluationBatch(record.batch);
    ['games', 'completed', 'random', 'actions', 'allActions', 'timeouts', 'lossTotal', 'lossGames',
      'turnTotal', 'turnGames']
      .forEach(field => { target[field] += record[field]; });
    target.expected += record.expected;
    ['tierGames', 'tierWins', 'tierScore', 'tierScoreGames', 'failureReasons',
      'movementTotals', 'movementGames'].forEach(field => evaluationCounterAdd(target[field], record[field]));
    batches.set(record.batch, target);
  });
  return [...batches.values()].sort((left, right) => left.batch - right.batch);
}
function filteredReadinessBatches(records, map, players) {
  const batches = new Map();
  records.filter(record => (map === 'all' || record.map === map)
    && (players === 'all' || record.players === players)).forEach(record => {
    const target = batches.get(record.batch) || emptyReadinessBatch(record.batch);
    evaluationCounterAdd(target.weightedTotals, record.weightedTotals);
    evaluationCounterAdd(target.sampleTotals, record.sampleTotals);
    batches.set(record.batch, target);
  });
  return [...batches.values()].sort((left, right) => left.batch - right.batch);
}
function evaluationLineChart(title, explanation, ordered, series, suffix, options = {}) {
  const width = 920, height = 300, left = 55, right = 20, top = 20, bottom = 40;
  const available = series.flatMap(item => item.values).filter(Number.isFinite);
  if (!ordered.length || !available.length) {
    return `<div class="evaluation-chart"><h3>${evaluationEscape(title)}</h3>`
      + `<p>${evaluationEscape(explanation)}</p><p class="hint">No data available.</p></div>`;
  }
  const baseline = options.baseline || [];
  const scaleValues = [...available, ...baseline];
  let minimum = options.allowNegative && scaleValues.length
    ? Math.min(0, ...scaleValues) : 0;
  let maximum = options.maximum || (scaleValues.length ? Math.max(...scaleValues) * 1.1 : 1);
  if (options.focusRange && scaleValues.length) {
    const low = Math.min(...scaleValues), high = Math.max(...scaleValues);
    const padding = Math.max((high - low) * .15, high * .05, 1);
    minimum = options.allowNegative ? low - padding : Math.max(0, low - padding);
    maximum = high + padding;
  }
  maximum = Math.max(maximum, minimum + 1);
  let tickStep = options.tickStep;
  if (!tickStep) {
    const rough = (maximum - minimum) / 5;
    const magnitude = 10 ** Math.floor(Math.log10(Math.max(rough, 1e-9)));
    const normalized = rough / magnitude;
    tickStep = (normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 5 ? 5 : 10) * magnitude;
  }
  minimum = Math.floor(minimum / tickStep) * tickStep;
  maximum = Math.ceil(maximum / tickStep) * tickStep;
  const xSpan = Math.max(ordered.length - 1, 1);
  const point = (index, value) => [
    left + index / xSpan * (width - left - right),
    top + (maximum - value) / (maximum - minimum) * (height - top - bottom),
  ];
  const grid = [];
  for (let value = minimum; value <= maximum + tickStep / 2; value += tickStep) {
    const y = point(0, value)[1];
    grid.push(`<line x1="${left}" y1="${y.toFixed(1)}" x2="${width-right}" y2="${y.toFixed(1)}" class="svg-grid"/>`
      + `<text x="5" y="${(y+4).toFixed(1)}">${Math.round(value).toLocaleString()}</text>`);
  }
  const tickIndexes = [...new Set([0,1,2,3,4,5].map(tick =>
    Math.round(tick * (ordered.length - 1) / 5)))];
  tickIndexes.forEach(index => {
    const x = point(index, 0)[0];
    grid.push(`<line x1="${x.toFixed(1)}" y1="${top}" x2="${x.toFixed(1)}" y2="${height-bottom}" class="svg-x-grid"/>`
      + `<text x="${x.toFixed(1)}" y="${height-10}" text-anchor="middle">batch ${ordered[index].batch}</text>`);
  });
  const lines = [], legend = [];
  if (options.zeroReference && minimum <= 0 && maximum >= 0) {
    const y = point(0, 0)[1];
    lines.push(`<line x1="${left}" y1="${y.toFixed(1)}" x2="${width-right}" `
      + `y2="${y.toFixed(1)}" stroke="#f97316" stroke-width="2" stroke-dasharray="8 5"/>`);
    legend.push('<span style="color:#fb923c">Zero boundary</span>');
  }
  series.forEach(item => {
    const coordinates = item.values.map((value, index) => Number.isFinite(value)
      ? [index, ...point(index, value), value] : null).filter(Boolean);
    if (!coordinates.length) return;
    let continuing = false;
    const path = item.values.map((value, index) => {
      if (!Number.isFinite(value)) { continuing = false; return null; }
      const [x, y] = point(index, value);
      const command = continuing ? 'L' : 'M'; continuing = true;
      return `${command}${x.toFixed(1)},${y.toFixed(1)}`;
    }).filter(Boolean).join(' ');
    const circles = coordinates.map(([index, x, y, value]) =>
      `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.5" fill="${item.color}">`
      + `<title>${evaluationEscape(item.label)}, batch ${ordered[index].batch}: ${value.toFixed(1)}${suffix}`
      + `${item.coverage ? ` (${item.coverage[index]} recorded)` : ''}</title></circle>`).join('');
    lines.push(`<path d="${path}" fill="none" stroke="${item.color}" stroke-width="2"/>${circles}`);
    legend.push(`<span style="color:${item.color}">${evaluationEscape(item.label)}</span>`);
  });
  if (baseline.length) {
    const path = baseline.map((value, index) => {
      const [x, y] = point(index, value); return `${index ? 'L' : 'M'}${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    lines.push(`<path d="${path}" fill="none" stroke="#f97316" stroke-width="2" stroke-dasharray="8 5"/>`);
    legend.push('<span style="color:#fb923c">Random-win baseline</span>');
  }
  return `<div class="evaluation-chart"><h3>${evaluationEscape(title)}</h3><p>${evaluationEscape(explanation)}</p>`
    + `<p class="chart-legend">${legend.join('')}</p><svg class="tier-svg" viewBox="0 0 ${width} ${height}">`
    + `${grid.join('')}${lines.join('')}</svg></div>`;
}
function turnLengthChart(ordered) {
  const known = ordered.reduce((total, entry) => total + entry.turnGames, 0);
  const completed = ordered.reduce((total, entry) => total + entry.completed, 0);
  return evaluationLineChart('Average player turns to finish',
    'Completed games only, counting from the saved start and including the final turn. '
    + `${known} of ${completed} matching completed games have turn counts. Older records are unavailable.`,
    ordered,[{label:'Turns/game',color:'#2563eb',values:ordered.map(entry =>
      entry.turnGames ? entry.turnTotal / entry.turnGames : null),
      coverage:ordered.map(entry => `${entry.turnGames}/${entry.completed}`)}], ' turns');
}
function renderTrainingTurnPanel(container) {
  const records = JSON.parse(container.querySelector('[data-training-turn-data]').textContent);
  const map = container.querySelector('[data-training-turn-map]').value;
  const players = container.querySelector('[data-training-turn-players]').value;
  const phase = container.querySelector('[data-training-turn-phase]').value;
  const batches = new Map();
  records.filter(record => (map === 'all' || record.map === map)
    && (players === 'all' || record.players === players)
    && (phase === 'all' || record.phase === phase)).forEach(record => {
    const target = batches.get(record.batch) || {
      batch:record.batch, completed:0, turnGames:0, turnTotal:0
    };
    ['completed','turnGames','turnTotal'].forEach(field => { target[field] += record[field]; });
    batches.set(record.batch,target);
  });
  const ordered = [...batches.values()].sort((left,right) => left.batch - right.batch);
  container.querySelector('[data-training-turn-panel]').innerHTML = turnLengthChart(ordered);
}
function renderEvaluationPanel(container) {
  const datasets = JSON.parse(container.querySelector('[data-evaluation-data]').textContent);
  const mode = container.querySelector('[data-evaluation-type]').value;
  const dataset = datasets[mode], records = dataset.records;
  const map = container.querySelector('[data-evaluation-map]').value;
  const players = container.querySelector('[data-evaluation-players]').value;
  const ordered = filteredEvaluationBatches(records, map, players);
  const panel = container.querySelector('[data-evaluation-panel]');
  const labels = {standard:'Standard',fresh:'Fresh'};
  container.querySelector('[data-evaluation-title]').textContent =
    `Evaluation — ${labels[mode]} — suite version ${dataset.suiteVersion}`;
  if (!ordered.length) {
    panel.innerHTML = '<p class="hint">No evaluation data matches these filters.</p>'; return;
  }
  const benchmark = mode === 'fresh';
  const tiers = [...new Set(ordered.flatMap(entry => Object.keys(entry.tierGames)))].sort();
  const tierColors = {'1':'#2563eb','2':'#16a34a','3':'#7c3aed','4':'#db2777','5':'#64748b'};
  const ratio = (entry, numerator, denominator) => Number.isFinite(entry[numerator])
    && Number.isFinite(entry[denominator]) && entry[denominator] > 0
    ? entry[numerator] / entry[denominator] : null;
  const hasMovementCoverage = (entry, fields) => entry.games > 0
    && fields.every(field => entry.movementGames[field] === entry.games);
  const movementRatio = (entry, numerator, denominator) =>
    hasMovementCoverage(entry, [numerator, denominator])
      ? ratio(entry.movementTotals, numerator, denominator) : null;
  const movementAveragePerGame = (entry, field) =>
    entry.games > 0 && entry.movementGames[field] === entry.games
      ? entry.movementTotals[field] / entry.games : null;
  const movementDifferenceRatio = (entry, totalNumerator, partNumerator,
    totalDenominator, partDenominator) => {
    const fields = [totalNumerator, partNumerator, totalDenominator, partDenominator];
    if (!hasMovementCoverage(entry, fields)) return null;
    const numerator = entry.movementTotals[totalNumerator] - entry.movementTotals[partNumerator];
    const denominator = entry.movementTotals[totalDenominator] - entry.movementTotals[partDenominator];
    return Number.isFinite(numerator) && Number.isFinite(denominator) && denominator > 0
      ? numerator / denominator : null;
  };
  const movementRatioToSum = (entry, numerator, denominatorFields) => {
    const fields = [numerator, ...denominatorFields];
    if (!hasMovementCoverage(entry, fields)) return null;
    const denominator = denominatorFields.reduce(
      (total, field) => total + entry.movementTotals[field], 0
    );
    return Number.isFinite(entry.movementTotals[numerator]) && denominator > 0
      ? entry.movementTotals[numerator] / denominator : null;
  };
  const moveRatio = entry => movementRatio(entry, 'move_action_count', 'spent_action_count');
  const avoidableMove1Ratio = entry => movementRatioToSum(entry,
    'single_piece_moves_with_multiple_available', [
      'normal_move_effective_capacity_2_moves', 'normal_move_effective_capacity_3_moves',
      'normal_move_effective_capacity_4_moves', 'normal_move_effective_capacity_5_moves',
    ]);
  const perHundredMoves = (entry, field) => {
    const value = movementRatio(entry, field, 'move_action_count');
    return value === null ? null : value*100;
  };
  const trainingReadiness = filteredReadinessBatches(
    datasets.trainingMovementRecords, map, players
  );
  const readinessValue = (entry, field) => entry.sampleTotals[field] > 0
    ? entry.weightedTotals[field] / entry.sampleTotals[field] : null;
  const winSeries = tiers.map(tier => ({label:`Tier ${tier}`,color:tierColors[tier],
    values:evaluationRolling(ordered.map(entry => entry.tierGames[tier]
      ? (entry.tierWins[tier] || 0) / entry.tierGames[tier] * 100 : null))}));
  const scoreSeries = tiers.map(tier => ({label:`Tier ${tier}`,color:tierColors[tier],
    values:evaluationRolling(ordered.map(entry => entry.tierScoreGames[tier]
      ? entry.tierScore[tier] / entry.tierScoreGames[tier] : null))}));
  const latest = ordered[ordered.length - 1];
  const failures = Object.entries(latest.failureReasons).map(([reason,count]) =>
    `${reason === 'action_limit' ? 'interaction_limit' : reason}: ${count}`);
  const fullBatch = records.filter(record => record.batch === latest.batch);
  const expected = Math.max(...fullBatch.map(record => record.expected));
  const recorded = fullBatch.reduce((total, record) => total + record.games, 0);
  if (expected > 0 && recorded < expected) {
    failures.push(`full suite: ${recorded}/${expected} results recorded`);
  }
  const status = failures.length
    ? `<p class="evaluation-warning"><strong>Latest-batch evaluation gaps:</strong> ${evaluationEscape(failures.join(', '))}</p>`
    : '<p class="evaluation-success">All matching latest-batch evaluation games completed normally.</p>';
  const latestWindow = dataset.latestSummaries[`${map}|${players}`];
  const windowDisplay = (field, percent = false) => {
    const value = latestWindow ? latestWindow[field] : null;
    if (!Number.isFinite(value)) return '&mdash;';
    return percent ? `${(value*100).toFixed(1)}%` : value.toFixed(1);
  };
  const windowScope = latestWindow && latestWindow.batchCount
    ? `${latestWindow.batchCount} fully recorded batch${latestWindow.batchCount === 1 ? '' : 'es'}, `
      + `batches ${latestWindow.firstBatch}&ndash;${latestWindow.lastBatch}`
    : 'No fully recorded batches match these filters';
  const latestSummary = datasets.mixedRepresentations
    ? '<p class="scope-note">Latest-window metrics are hidden in this explicitly mixed historical view. Generate the latest representation report for comparable measurements.</p>'
    : '<section class="latest-window"><h3>Latest 10 fully recorded batches</h3>'
    + `<p class="hint">${windowScope}. Ratios use summed numerators and denominators. Win and score metrics use completed games only. Paid actions and movement include incomplete games; missing counts leave gaps.</p>`
    + '<div class="statistics latest-window-statistics">'
    + `<div><strong>Tier 1 win share</strong><span>${windowDisplay('tierOneWinShare',true)}</span></div>`
    + `<div><strong>Average paid actions/game</strong><span>${windowDisplay('averagePaidActions')}</span></div>`
    + `<div><strong>Recorded interaction-limit rate</strong><span>${windowDisplay('interactionLimitRate',true)}</span></div>`
    + `<div><strong>Under-capacity normal Move</strong><span>${windowDisplay('underCapacityMoveRate',true)}</span></div>`
    + [2,3,4,5].map(capacity => `<div><strong>Move${capacity} full-capacity</strong>`
      + `<span>${windowDisplay(`move${capacity}FullCapacityRate`,true)}</span></div>`).join('')
    + '</div></section>';
  const randomBaseline = evaluationRolling(ordered.map(entry => entry.completed ? entry.random/entry.completed*100 : null));
  const interactionValues = ordered.map(entry => entry.games ? entry.allActions/entry.games : null);
  const paidActionValues = ordered.map(entry => movementAveragePerGame(entry,'spent_action_count'));
  const pathologySeries = [
    ['Pointless normal Moves / 100','pointless_normal_move_workflows','#dc2626'],
    ['Immediate Q-Undo / 100','immediate_one_piece_q_undos','#f59e0b'],
    ['Avoidable extra Move actions / 100','avoidable_extra_move_actions','#7c3aed'],
  ].map(([label,field,color]) => ({label,color,values:ordered.map(entry =>
    perHundredMoves(entry,field))}));
  const lossValues = ordered.map(entry => entry.lossGames ? entry.lossTotal/entry.lossGames : null);
  const evaluationLoss = mode === 'standard' ? evaluationLineChart(
    'Evaluation loss by batch','Each point averages completed fixed evaluation boards.',ordered,
    [{label:'Evaluation loss',color:'#2563eb',values:lossValues},
      {label:'Five-batch average',color:'#16a34a',values:evaluationRolling(lossValues,5)}],
    '',{focusRange:true}) : '';
  const freshTierOne = mode === 'fresh' ? evaluationLineChart(
    'Tier 1 win rate by player count',
    'Descriptive rolling 10-batch win share across the same fixed fresh positions; relative share is not a standalone measure of model strength.',
    ordered,['3','4','5'].map((playerCount,index) => ({label:`Tier 1 — ${playerCount}P`,
      color:['#60a5fa','#4ade80','#fb923c'][index],values:evaluationRolling((() => {
        const playerBatches = new Map(filteredEvaluationBatches(
          records,map,players === 'all' ? playerCount : players
        ).map(entry => [entry.batch,entry]));
        return ordered.map(({batch}) => {
          const entry = playerBatches.get(batch);
          return entry && entry.tierGames['1']
            ? (entry.tierWins['1'] || 0)/entry.tierGames['1']*100 : null;
        });
      })())})).filter((_series,index) => players === 'all' || players === String(index+3)),
    '%',{maximum:100}) : '';
  const gameQuality = '<section class="evaluation-group"><h3>Game quality / strength</h3>'
    + '<p>Tier win shares are descriptive comparisons among policies from the same evolving model; a higher Tier 1 share is not automatically better.</p>'
    + freshTierOne + evaluationLoss
    + evaluationLineChart('Win share by tier','Rolling 10-batch policy-tier shares.',ordered,
      winSeries,'%',{maximum:100,baseline:randomBaseline})
    + evaluationLineChart('Average final score by tier',
      'Rolling 10-batch averages across the same fixed positions.',ordered,scoreSeries,
      ' points',{focusRange:true,tickStep:5})
    + evaluationLineChart('Average interactions per game',
      'Counts recorded interactions, including multi-step clicks and automatic transitions, in all recorded games.',ordered,
      [{label:'Interactions/game',color:'#2563eb',values:interactionValues}],' interactions')
    + evaluationLineChart('Average paid actions per game',
      'Counts paid Hansa actions in all recorded games; multi-click workflows count once.',ordered,
      [{label:'Paid actions/game',color:'#16a34a',values:paidActionValues}],' paid actions')
    + turnLengthChart(ordered)
    + (benchmark ? evaluationLineChart('Fresh-game interaction-limit rate',
      'Percent of recorded fresh evaluation results ending at the interaction limit; excludes unrecorded failed attempts.',ordered,
      [{label:'Interaction-limit rate',color:'#dc2626',values:ordered.map(entry =>
        entry.timeouts/entry.games*100)}],'%',{maximum:100}) : '') + '</section>';
  const moveExecution = '<section class="evaluation-group"><h3>Move execution</h3>'
    + '<p>Counts observed actions in all recorded games, including incomplete games.</p>'
    + evaluationLineChart('Move capacity utilization by depth',
      'In unmasked evaluation games, percent of normal Move workflows that used all pieces they were actually capable of moving.',ordered,
      [2,3,4,5].map((capacity,index) => ({label:`Move${capacity}`,
        color:['#2563eb','#16a34a','#f59e0b','#7c3aed'][index],values:ordered.map(entry => {
          const value=movementRatio(entry,`normal_move_capacity_${capacity}_moved_${capacity}`,
            `normal_move_effective_capacity_${capacity}_moves`);
          return value === null ? null : value*100;
        })})),'%',{maximum:100})
    + evaluationLineChart('Avoidable Move1 %',
      'Normal Moves that stopped after one piece even though effective capacity was at least two.',
      ordered,[{label:'Avoidable Move1',color:'#dc2626',values:ordered.map(entry => {
        const value=avoidableMove1Ratio(entry); return value === null ? null : value*100;
      })}],'%',{maximum:100})
    + evaluationLineChart('Movement pathology','Bad movement outcomes per 100 normal Moves. '
      + 'Permanent Move Any 2 and inseparable legacy counts are excluded.',
      ordered,pathologySeries,' / 100',{maximum:100})
    + evaluationLineChart('Move → Claim effectiveness',
      'Percent of route-creating Moves followed by an immediate Claim.',ordered,
      [{label:'Overall',color:'#2563eb',values:ordered.map(entry => {
        const value=movementRatio(entry,'move_claim_conversions','moves_creating_claimable_route');
        return value === null ? null : value*100;
      })},{label:'Move1',color:'#f59e0b',values:ordered.map(entry => {
        const value=movementRatio(entry,'single_piece_move_claim_conversions',
          'single_piece_moves_creating_claimable_route');
        return value === null ? null : value*100;
      })},{label:'Move2+',color:'#16a34a',values:ordered.map(entry => {
        const value=movementDifferenceRatio(entry,'move_claim_conversions',
          'single_piece_move_claim_conversions','moves_creating_claimable_route',
          'single_piece_moves_creating_claimable_route');
        return value === null ? null : value*100;
      })}],'%',{maximum:100})
    + evaluationLineChart('Move usage',
      'Normal Move actions as a percent of paid actions. Higher usage is not inherently better; intelligent execution matters more than frequency.',ordered,
      [{label:'Normal Move actions',color:'#2563eb',values:ordered.map(entry => {
        const value=moveRatio(entry); return value === null ? null : value*100;
      })}],'%',{maximum:100}) + '</section>';
  const continuationQ1 = evaluationLineChart('Move continuation Q1 pickup by holding depth',
    'Training telemetry showing how often a continuation pickup is the Q1 semantic family before placement at each holding depth.',
    trainingReadiness,[1,2,3,4].map((depth,index) => ({label:`H${depth}`,
      color:['#2563eb','#16a34a','#f59e0b','#7c3aed'][index],values:trainingReadiness.map(entry => {
        const value=readinessValue(entry,`move_pickup_ranking_holding_${depth}_q1_pickup_fraction`);
        return value === null ? null : value*100;
      })})),'%',{maximum:100});
  const continuationTarget = evaluationLineChart('Move continuation ranking target',
    'Best pickup minus best premature placement. Above zero means a pickup is Q1; below zero means every pickup trails a placement.',
    trainingReadiness,[2,3,4].map((depth,index) => ({label:`H${depth}`,
      color:['#16a34a','#f59e0b','#7c3aed'][index],values:trainingReadiness.map(entry =>
        readinessValue(entry,`move_pickup_ranking_holding_${depth}_best_pickup_minus_best_placement_gap_mean`))})),
    '',{focusRange:true,allowNegative:true,zeroReference:true});
  const strictGapField = depth => depth === 1
    ? 'move_pickup_ranking_holding_1_worst_pickup_minus_best_placement_gap_mean'
    : `move_pickup_ranking_holding_${depth}_strict_worst_pickup_minus_best_placement_gap_mean`;
  const strictMarginField = depth => depth === 1
    ? 'move_pickup_ranking_holding_1_margin_satisfied_fraction'
    : `move_pickup_ranking_holding_${depth}_strict_margin_satisfied_fraction`;
  const advancedMove = '<details class="diagnostic-section"><summary>Advanced Move diagnostics</summary>'
    + '<p>H1 still optimizes the strict boundary. For H2/H3/H4 these retained strict-family measures are secondary diagnostics.</p>'
    + evaluationLineChart('Strict worst-pickup boundary gap',
      'Worst pickup minus best premature placement by holding depth.',trainingReadiness,
      [1,2,3,4].map((depth,index) => ({label:`H${depth}`,
        color:['#2563eb','#16a34a','#f59e0b','#7c3aed'][index],
        values:trainingReadiness.map(entry => readinessValue(entry,strictGapField(depth)))})),
      '',{focusRange:true,allowNegative:true,zeroReference:true})
    + evaluationLineChart('Strict margin satisfied',
      'Percent of samples where the worst pickup leads the best placement by the full margin.',
      trainingReadiness,[1,2,3,4].map((depth,index) => ({label:`H${depth}`,
        color:['#2563eb','#16a34a','#f59e0b','#7c3aed'][index],values:trainingReadiness.map(entry => {
          const value=readinessValue(entry,strictMarginField(depth));
          return value === null ? null : value*100;
        })})),'%',{maximum:100})
    + evaluationLineChart('All pickups above all placements',
      'Retained strict-family ordering diagnostic by holding depth.',trainingReadiness,
      [1,2,3,4].map((depth,index) => ({label:`H${depth}`,
        color:['#2563eb','#16a34a','#f59e0b','#7c3aed'][index],values:trainingReadiness.map(entry => {
          const value=readinessValue(entry,
            `move_pickup_ranking_holding_${depth}_all_pickups_above_all_placements_fraction`);
          return value === null ? null : value*100;
        })})),'%',{maximum:100}) + '</details>';
  const optimizationDiagnostics = '<details class="diagnostic-section"><summary>Advanced optimization diagnostics</summary>'
    + evaluationLineChart('Independent Q-gradient norms',
      'Primary-Q and Move-ranking streams before and after independent clipping, plus their combined norm.',
      trainingReadiness,[['Primary Q preclip','q_primary_grad_norm_preclip','#2563eb'],
        ['Primary Q postclip','q_primary_grad_norm_postclip','#60a5fa'],
        ['Move ranking preclip','move_ranking_grad_norm_preclip','#16a34a'],
        ['Move ranking postclip','move_ranking_grad_norm_postclip','#4ade80'],
        ['Combined after independent clip','q_combined_grad_norm_after_independent_clip','#7c3aed']]
        .map(([label,field,color]) => ({label,color,values:trainingReadiness.map(entry =>
          readinessValue(entry,field))})),'',{focusRange:true})
    + evaluationLineChart('Independent Q-gradient clip scales',
      'Fraction of each gradient stream retained by its independent clipping step.',trainingReadiness,
      [['Primary Q','q_primary_grad_clip_scale','#2563eb'],
        ['Move ranking','move_ranking_grad_clip_scale','#16a34a']]
        .map(([label,field,color]) => ({label,color,values:trainingReadiness.map(entry => {
          const value=readinessValue(entry,field); return value === null ? null : value*100;
        })})),'%',{maximum:100})
    + evaluationLineChart('Primary-Q / Move-ranking gradient cosine',
      'Directional alignment of the independently accumulated gradient streams.',trainingReadiness,
      [{label:'Gradient cosine',color:'#7c3aed',values:trainingReadiness.map(entry =>
        readinessValue(entry,'q_primary_move_ranking_grad_cosine'))}],
      '',{focusRange:true,allowNegative:true,zeroReference:true}) + '</details>';
  panel.innerHTML = latestSummary + status + gameQuality + moveExecution
    + '<section class="evaluation-group"><h3>Move continuation training</h3>'
    + continuationQ1 + continuationTarget + '</section>' + advancedMove
    + optimizationDiagnostics;
}
document.querySelectorAll('.training-turn-performance').forEach(container => {
  const update = () => renderTrainingTurnPanel(container);
  ['map','players','phase'].forEach(field =>
    container.querySelector(`[data-training-turn-${field}]`).addEventListener('change', update));
  update();
});
document.querySelectorAll('.evaluation-performance').forEach(container => {
  const update = () => renderEvaluationPanel(container);
  container.querySelector('[data-evaluation-type]').addEventListener('change', update);
  container.querySelector('[data-evaluation-map]').addEventListener('change', update);
  container.querySelector('[data-evaluation-players]').addEventListener('change', update);
  update();
});
"""  # noqa: E501 - Embedded JavaScript follows JavaScript formatting conventions.


@dataclass
class Series:
    """Complete ordered plot data; the browser groups only the visible window."""

    max_points: int
    points: list[tuple[float, float]] = field(default_factory=list)

    def add(self, x_value: float, y_value: float) -> None:
        self.points.append((x_value, y_value))


def _number(value: str | None) -> float | None:
    try:
        parsed = float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None
    return parsed if parsed is not None and math.isfinite(parsed) else None


def _row_value(row: dict[str, str], column: str) -> float | None:
    return _number(row.get(column))


def _turn_count(row):
    """Only use recorded integer turn fields; old or inconsistent rows are unknown."""
    try:
        start, end, count = (
            int(row[field]) for field in ("starting_turn", "ending_turn", "turn_count")
        )
    except (KeyError, TypeError, ValueError):
        return None
    if not 1 <= start <= end or count not in (end - start, end - start + 1):
        return None
    return count


def _json_list(value: str | None):
    try:
        result = json.loads(value or "[]")
    except (json.JSONDecodeError, TypeError):
        return []
    return result if isinstance(result, list) else []


def _record_earned_upgrade_row(counts, row, interpreted, tiers):
    """Only known, completed games contribute; every observed seat counts (including zero)."""
    run_type = interpreted.run_type
    try:
        player_count = int(row.get("player_count") or 0)
    except (ValueError, TypeError):
        player_count = 0
    values = earned_upgrade_values(row, player_count, tiers)
    if values is None:
        counts["earned_upgrade_coverage"][run_type, "unknown"] += 1
        return

    counts["earned_upgrade_coverage"][run_type, "known"] += 1
    if run_type == "training":
        stage = interpreted.run.removeprefix("training_").removesuffix("_zero_epsilon")
    elif interpreted.evaluation_set == "fresh":
        stage = "fresh"
    else:
        scenario = interpreted.scenario.lower()
        stage = (
            maturity_from_stage_name(scenario)
            if scenario.startswith(("fresh", "early", "mid", "late", "end", "near_"))
            else "unknown"
        )

    groups = counts["earned_upgrade_groups"]
    batch = _number(row.get("batch#"))
    if batch is not None and batch >= 0 and batch.is_integer():
        if run_type == "training" and stage == "fresh":
            fresh = counts["fresh_earned_upgrade_batches"].setdefault(
                (int(batch), player_count), {"games": 0, "upgrades": 0}
            )
            fresh["games"] += 1
            fresh["upgrades"] += sum(sum(advances) for advances in values)
        record = counts["earned_upgrade_batches"].setdefault(
            (run_type, int(batch)),
            {"player_games": 0, "totals": [0] * len(EARNED_UPGRADE_ABILITIES)},
        )
        record["player_games"] += player_count
        for advances in values:
            for ability, count in enumerate(advances):
                record["totals"][ability] += count
    for seat, (tier, advances) in enumerate(zip(tiers, values), 1):
        for group, stage_label, label in (
            ("overall", "all", "All players"),
            ("stage", stage, stage.title()),
            ("tier", "all", f"T{tier}"),
            ("seat", "all", f"Seat {seat}"),
            ("stage_tier", stage, f"T{tier}"),
            ("stage_seat", stage, f"Seat {seat}"),
        ):
            record = groups.setdefault(
                (run_type, group, stage_label, label),
                {"player_games": 0, "totals": [0] * len(EARNED_UPGRADE_ABILITIES)},
            )
            record["player_games"] += 1
            for ability, count in enumerate(advances):
                record["totals"][ability] += count


def _representation(row):
    """Missing columns are the historical scalar/native/legacy layout."""
    representation = ":".join(
        (str(row.get(key) or "").strip() or default)
        for key, default in (
            ("model_layout_version", "1"),
            ("owner_input_version", "1"),
            ("post_symmetry_version", "0"),
            ("action_selection_protocol", "legacy"),
        )
    )
    representation += ":wide" if str(row.get("hidden_width_version") or "0") == "1" else ""
    reward_protocol = str(row.get("reward_attribution_protocol") or "").strip()
    if reward_protocol and reward_protocol != "legacy-reward-to-go":
        representation += f":{reward_protocol}"
    planner_protocol = str(row.get("route_planning_protocol") or "").strip()
    if planner_protocol and planner_protocol != "off":
        representation += f":route-planning-{planner_protocol}"
        # Mode is a per-game exposure, not a model representation. The
        # dashboard separately filters source (training/evaluation) and mode.
    return representation


def _valid_run(row):
    return bool(row.get("run")) or (row.get("run_type") or "").strip().lower() in (
        "training",
        "training_timeout",
        "evaluation",
    )


def _representations(path):
    """Record historical cohorts; the highest batch/game identifies the latest."""
    inventory = {}
    latest = None
    newest = (-1, -1, -1)
    with path.open(newline="", encoding="utf-8-sig") as source:
        for index, row in enumerate(csv.DictReader(source)):
            if not _valid_run(row):
                continue
            key = _representation(row)
            batch = int(_number(row.get("batch#")) or 0)
            order = (batch, _number(row.get("game#")) or 0, index)
            if order > newest:
                newest, latest = order, key
            entry = inventory.setdefault(key, {"rows": 0, "first": batch, "last": batch})
            entry["rows"] += 1
            entry["first"] = min(entry["first"], batch)
            entry["last"] = max(entry["last"], batch)
    return latest, inventory


TIER_STAT_FIELDS = (
    "tier_games",
    "tier_wins",
    "tier_games_by_player_count",
    "tier_wins_by_player_count",
    "tier_score_total_by_player_count",
    "tier_score_games_by_player_count",
    "winning_score_total",
    "winning_score_count",
    "winning_score_min",
    "winning_score_max",
    "losing_score_total",
    "losing_score_count",
    "losing_score_min",
    "losing_score_max",
    "ties_by_player_count",
)


def _record_tier_stats(counts, player_count, assigned_tiers, winner_tiers, final_scores):
    for tier in assigned_tiers:
        counts["tier_games"][str(tier)] += 1
        counts["tier_games_by_player_count"][(player_count, str(tier))] += 1
    win_share = 1 / len(winner_tiers) if winner_tiers else 0
    for tier in winner_tiers:
        counts["tier_wins"][str(tier)] += win_share
        counts["tier_wins_by_player_count"][(player_count, str(tier))] += win_share
    if len(winner_tiers) > 1:
        counts["ties_by_player_count"][player_count] += 1
    winning_tier_ids = {str(tier) for tier in winner_tiers}
    for tier, score in zip(assigned_tiers, final_scores):
        if isinstance(score, int | float):
            tier = str(tier)
            key = (player_count, tier)
            counts["tier_score_total_by_player_count"][key] += score
            counts["tier_score_games_by_player_count"][key] += 1
            if not winning_tier_ids:
                continue  # Unrecorded winner is not evidence every seat lost.
            result = "winning" if tier in winning_tier_ids else "losing"
            counts[f"{result}_score_total"][key] += score
            counts[f"{result}_score_count"][key] += 1
            minimums = counts[f"{result}_score_min"]
            maximums = counts[f"{result}_score_max"]
            minimums[key] = score if key not in minimums else min(minimums[key], score)
            maximums[key] = score if key not in maximums else max(maximums[key], score)


def read_results(path: Path, max_points: int, representation="latest"):
    latest_representation, inventory = _representations(path)
    selected = latest_representation if representation == "latest" else representation
    mode_filter = None
    if selected and ":adaptive-goal-" in selected:
        selected, mode_filter = selected.rsplit(":adaptive-goal-", 1)
    if selected not in (None, "all") and selected not in inventory:
        raise ValueError(f"Unknown representation {selected!r}; available: {', '.join(inventory)}")
    selected_rows = 0
    series = {
        (column, run_type): Series(max_points)
        for column, _title in CHART_COLUMNS
        for run_type in ("training", "evaluation")
    }
    series["rolling_median_50", "training"] = Series(max_points)
    recent_training_losses = deque(maxlen=50)
    counts = {
        "run_type": Counter(),
        "run": Counter(),
        "scenario": Counter(),
        "completion_reason": Counter(),
        "map": Counter(),
        "player_count": Counter(),
        "tier_games": Counter(),
        "tier_wins": Counter(),
        "tier_games_by_player_count": Counter(),
        "tier_wins_by_player_count": Counter(),
        "tier_score_total_by_player_count": Counter(),
        "tier_score_games_by_player_count": Counter(),
        "winning_score_total": Counter(),
        "winning_score_count": Counter(),
        "winning_score_min": Counter(),
        "winning_score_max": Counter(),
        "losing_score_total": Counter(),
        "losing_score_count": Counter(),
        "losing_score_min": Counter(),
        "losing_score_max": Counter(),
        "ties_by_player_count": Counter(),
        "evaluation_map_player_batches": {},
        "evaluation_versions": {},
        "evaluation_set_versions": {},
        "current_evaluation_suite_version": 0,
        "fresh_evaluation_map_player_batches": {},
        "current_fresh_evaluation_suite_version": 0,
        "training_movement_readiness_batches": {},
        "training_turn_batches": {},
        "earned_upgrade_groups": {},
        "earned_upgrade_coverage": Counter(),
        "earned_upgrade_batches": {},
        "fresh_earned_upgrade_batches": {},
        "overview_batches": {},
        "tier_scopes": {},
    }
    row_count = 0
    training_game_number = 0
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        fields = set(reader.fieldnames or ())
        if "game#" not in fields or not ({"run", "run_type"} & fields):
            raise ValueError("Missing required CSV column(s): game# and run (or legacy run_type)")

        for row_count, row in enumerate(reader, start=1):
            if not _valid_run(row):
                continue
            interpreted = interpret_results_row(row)
            run_type = interpreted.run_type
            if interpreted.completion_reason != row.get("completion_reason", ""):
                row["completion_reason"] = interpreted.completion_reason
            completion_reason = row.get("completion_reason", "normal") or "normal"
            completed = str(
                row.get("completed", "true")
            ).strip().lower() != "false" and completion_reason not in {
                "action_limit",
                "engine_dead_end",
                "no_replacement_route",
            }
            # Maintain the original training-game coordinate across cohort filters.
            if run_type == "training" and completed:
                training_game_number += 1
            if selected not in (None, "all") and _representation(row) != selected:
                continue
            if (
                mode_filter
                and (str(row.get("adaptive_goal_mode") or "").strip() or "unknown") != mode_filter
            ):
                continue
            selected_rows += 1
            counts["run"][interpreted.run] += 1
            record_overview(
                counts["overview_batches"],
                row,
                interpreted,
                completed,
                _turn_count(row) if completed else None,
            )
            if run_type == "training" and not completed:
                counts["completion_reason"][completion_reason] += 1
                continue
            counts["run_type"][run_type] += 1
            game_number = _number(row.get("game#")) or float(row_count)
            chart_game_number = (
                float(training_game_number) if run_type == "training" else game_number
            )
            latest_loss = _row_value(row, "latest_loss")
            if run_type == "training" and latest_loss is not None:
                recent_training_losses.append(latest_loss)
                series["rolling_median_50", "training"].add(
                    chart_game_number, statistics.median(recent_training_losses)
                )
            for name in counts:
                if name not in {"run", "run_type"} and name in row:
                    counts[name][row.get(name, "unknown") or "unknown"] += 1
            player_count = row.get("player_count", "unknown") or "unknown"
            turn_count = _turn_count(row) if completed else None
            assigned_tiers = _json_list(row.get("tier_to_seat_assignments"))
            winner_tiers = _json_list(row.get("winner_tier"))
            final_scores = _json_list(row.get("final_player_scores"))
            if completed:
                _record_earned_upgrade_row(counts, row, interpreted, assigned_tiers)

            if run_type == "training":
                batch = int(_number(row.get("batch#")) or 0)
                map_num = row.get("map", "unknown") or "unknown"
                phase = interpreted.run.removeprefix("training_").removesuffix("_zero_epsilon")
                turns = counts["training_turn_batches"].setdefault(
                    (map_num, player_count, phase, batch),
                    {"completed": 0, "turn_games": 0, "turn_total": 0},
                )
                turns["completed"] += 1
                if turn_count is not None:
                    turns["turn_games"] += 1
                    turns["turn_total"] += turn_count
                readiness_values = []
                for field, sample_field in TRAINING_MOVEMENT_DIAGNOSTIC_FIELDS.items():
                    value = _row_value(row, field)
                    samples = 1.0 if sample_field is None else _row_value(row, sample_field)
                    if value is not None and samples is not None and samples > 0:
                        readiness_values.append((field, value, samples))
                if readiness_values:
                    key = (map_num, player_count, batch)
                    readiness = counts["training_movement_readiness_batches"].setdefault(
                        key,
                        {
                            "weighted_totals": Counter(),
                            "sample_totals": Counter(),
                        },
                    )
                    for field, value, samples in readiness_values:
                        readiness["weighted_totals"][field] += value * samples
                        readiness["sample_totals"][field] += samples
            if run_type == "evaluation":
                timeout = completion_reason == "action_limit"
                batch = int(_number(row.get("batch#")) or 0)
                map_num = row.get("map", "unknown") or "unknown"
                evaluation_set = interpreted.evaluation_set or "mid_late_end"
                recorded_suite_version = _number(row.get("evaluation_suite_version"))
                suite_version = 1 if recorded_suite_version is None else int(recorded_suite_version)
                set_versions = counts["evaluation_set_versions"].setdefault(evaluation_set, {})
                version = set_versions.setdefault(
                    suite_version,
                    {
                        "map_player_batches": {},
                    },
                )
                targets = ((version["map_player_batches"], (map_num, player_count, batch)),)
                movement_values = {field: _row_value(row, field) for field in MOVEMENT_COUNT_FIELDS}
                if movement_values["pointless_normal_move_workflows"] is None:
                    # The combined total is normal Move plus permanent Move Any 2.
                    combined = movement_values["pointless_move_workflows"]
                    permanent = movement_values["pointless_move_any2_workflows"]
                    if (
                        combined is not None
                        and permanent is not None
                        and 0 <= permanent <= combined
                    ):
                        movement_values["pointless_normal_move_workflows"] = combined - permanent
                evaluation_win_share = 1 / len(winner_tiers) if winner_tiers else 0
                for collection, key in targets:
                    evaluation = collection.setdefault(
                        key,
                        {
                            "games": 0,
                            "completed": 0,
                            "completion_reasons": Counter(),
                            "failure_reasons": Counter(),
                            "random": 0.0,
                            "tier_games": Counter(),
                            "tier_wins": Counter(),
                            "tier_score": Counter(),
                            "tier_score_games": Counter(),
                            "actions": 0,
                            "all_actions": 0,
                            "timeouts": 0,
                            "loss_total": 0.0,
                            "loss_games": 0,
                            "turn_games": 0,
                            "turn_total": 0,
                            "expected": 0,
                            "movement_totals": Counter(),
                            "movement_games": Counter(),
                        },
                    )
                    evaluation["games"] += 1
                    if completed:
                        evaluation["random"] += 1 / int(player_count)
                    evaluation["completion_reasons"][completion_reason] += 1
                    evaluation["timeouts"] += int(timeout)
                    action_count = int(_number(row.get("action_count")) or 0)
                    evaluation["all_actions"] += action_count
                    if completed:
                        evaluation["completed"] += 1
                        evaluation["actions"] += action_count
                        if turn_count is not None:
                            evaluation["turn_games"] += 1
                            evaluation["turn_total"] += turn_count
                    else:
                        evaluation["failure_reasons"][completion_reason] += 1
                    evaluation_loss = _row_value(row, "latest_loss")
                    if completed and evaluation_loss is not None:
                        evaluation["loss_total"] += evaluation_loss
                        evaluation["loss_games"] += 1
                    evaluation["expected"] = max(
                        evaluation["expected"],
                        int(_number(row.get("evaluation_suite_size")) or 0),
                    )
                    for field, value in movement_values.items():
                        if value is not None:
                            evaluation["movement_totals"][field] += value
                            evaluation["movement_games"][field] += 1
                    if completed:
                        evaluation["tier_games"].update(assigned_tiers)
                        for tier, score in zip(assigned_tiers, final_scores):
                            if isinstance(score, int | float):
                                evaluation["tier_score"][tier] += score
                                evaluation["tier_score_games"][tier] += 1
                        for tier in winner_tiers:
                            evaluation["tier_wins"][tier] += evaluation_win_share
                if not completed:
                    assigned_tiers = winner_tiers = final_scores = ()
            _record_tier_stats(counts, player_count, assigned_tiers, winner_tiers, final_scores)
            if completed:
                if run_type == "training":
                    scopes = ["training_all"]
                    if interpreted.run.removesuffix("_zero_epsilon") == "training_fresh":
                        scopes.append("training_fresh")
                else:
                    # Suite-version filtering matches the main evaluation view.
                    scopes = [
                        (
                            "evaluation_fresh"
                            if evaluation_set == "fresh"
                            else "evaluation_standard",
                            suite_version,
                        )
                    ]
                for scope in scopes:
                    scoped = counts["tier_scopes"].setdefault(
                        scope, {field: Counter() for field in TIER_STAT_FIELDS}
                    )
                    _record_tier_stats(
                        scoped, player_count, assigned_tiers, winner_tiers, final_scores
                    )
            for column, _title in CHART_COLUMNS:
                value = _row_value(row, column)
                if value is not None:
                    series[column, run_type].add(chart_game_number, value)
    counts["evaluation_versions"] = counts["evaluation_set_versions"].get("mid_late_end", {})
    if counts["evaluation_versions"]:
        latest_version = max(counts["evaluation_versions"])
        latest = counts["evaluation_versions"][latest_version]
        counts["current_evaluation_suite_version"] = latest_version
        counts["evaluation_map_player_batches"] = latest["map_player_batches"]
    fresh_versions = counts["evaluation_set_versions"].get("fresh", {})
    if fresh_versions:
        latest_version = max(fresh_versions)
        latest = fresh_versions[latest_version]
        counts["current_fresh_evaluation_suite_version"] = latest_version
        counts["fresh_evaluation_map_player_batches"] = latest["map_player_batches"]
    counts["representation"] = {
        "selected": selected,
        "latest": latest_representation,
        "inventory": inventory,
        "selected_rows": selected_rows,
        "mixed": selected == "all" and len(inventory) > 1,
    }
    return row_count, series, counts


def _percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _statistics(points):
    values = [value for _game, value in points]
    p95 = _percentile(values, 0.95)
    comparison_size = max(1, len(values) // 10)
    starting_median = statistics.median(values[:comparison_size])
    latest_median = statistics.median(values[-comparison_size:])
    change = (latest_median - starting_median) / starting_median * 100 if starting_median else 0.0
    entries = (
        ("Median", statistics.median(values)),
        ("Average", statistics.fmean(values)),
        ("95% of losses below", p95),
        ("Starting 10% median", starting_median),
        ("Latest 10% median", latest_median),
        ("Beginning-to-latest change (%)", change),
    )
    return "".join(
        f"<div><strong>{html.escape(label)}</strong><span>{value:,.1f}%</span></div>"
        if label.endswith("(%)")
        else f"<div><strong>{html.escape(label)}</strong><span>{value:,.0f}</span></div>"
        for label, value in entries
    )


def _chart(chart_id, title, training, evaluation, median=()):
    if not training and not evaluation:
        return ""
    payload = html.escape(
        json.dumps(
            {"training": training, "evaluation": evaluation, "median": median},
            separators=(",", ":"),
        ),
        quote=True,
    )
    median_legend = (
        '<span class="median-key">Rolling median line (latest 50 games)</span>' if median else ""
    )
    return f"""
    <section class="card chart" data-series="{payload}">
      <div class="chart-heading"><h2>{html.escape(title)}</h2><div>
        <button type="button" data-action="scale">Scale: log</button>
        <button type="button" data-action="focus">Range: focus 95%</button>
        <button type="button" data-action="reset">Reset zoom</button>
      </div></div>
      <div class="statistics">{_statistics(training or evaluation)}</div>
      <canvas id="{html.escape(chart_id)}" aria-label="{html.escape(title)}"></canvas>
      <p class="chart-legend"><span class="loss-key">Loss line and points</span>
        <span class="range-key">Grouped minimum-to-maximum range</span>
        {median_legend}
        <span class="trend-key">Overall trend line</span></p>
      <div class="tooltip" hidden></div>
      <p class="hint">At most 750 groups are drawn. Hover for each group's average and range;
        zoom in to reveal finer detail down to individual games.</p>
    </section>"""


def _dashboard_summary(counts):
    training_games = counts["run_type"]["training"]
    evaluation_games = counts["run_type"]["evaluation"]
    timeouts = counts["completion_reason"]["action_limit"]
    return (
        '<section class="card compact-summary">'
        f"<div><strong>Completed training games</strong><span>{training_games:,}</span></div>"
        f"<div><strong>Recorded evaluation games</strong><span>{evaluation_games:,}</span></div>"
        "<div><strong>Recorded interaction-limit terminations</strong>"
        f"<span>{timeouts:,}</span></div>"
        '<p class="hint">Counts use saved CSV rows. Failed attempts that were retried or '
        "never recorded may be absent; these are not totals for every attempt.</p>"
        "</section>"
    )


def _svg_grouped_bar_chart(
    values, *, maximum, suffix="", baselines=None, group_by_player_count=False
):
    """Render one narrow bar for every tier/player-count combination."""
    width, height = 1000, 320
    left, right, top, bottom = 52, 986, 18, 240
    plot_height = bottom - top
    colors = PLAYER_COLORS

    def y_position(value):
        return bottom - min(max(value, 0), maximum) / maximum * plot_height

    grid = []
    for fraction in (0, 0.25, 0.5, 0.75, 1):
        value = maximum * fraction
        y_value = y_position(value)
        grid.append(
            f'<line x1="{left}" y1="{y_value:.2f}" x2="{right}" y2="{y_value:.2f}" '
            f'class="svg-grid"/><text x="{left - 6}" y="{y_value + 4:.2f}" '
            f'text-anchor="end">{value:.0f}{suffix}</text>'
        )

    groups = []
    for tier, player_count, _value, _detail in values:
        group = player_count if group_by_player_count else tier
        if group not in groups:
            groups.append(group)
    gap_units = 0.55
    total_units = len(values) + max(len(groups) - 1, 0) * gap_units
    spacing = (right - left) / max(total_units, 1)
    bar_width = min(34, spacing * 0.62)
    bars = []
    group_centers = {group: [] for group in groups}
    group_positions = dict.fromkeys(groups, 0)
    group_sizes = {
        group: sum(
            (player_count if group_by_player_count else tier) == group
            for tier, player_count, _value, _detail in values
        )
        for group in groups
    }
    for index, (tier, player_count, value, detail) in enumerate(values):
        group = player_count if group_by_player_count else tier
        group_index = groups.index(group)
        if group_by_player_count:
            group_width = (right - left) / len(groups)
            cluster_center = left + group_width * (group_index + 0.5)
            cluster_spacing = min(46, group_width * 0.7 / group_sizes[group])
            position = group_positions[group]
            center = cluster_center + (position - (group_sizes[group] - 1) / 2) * cluster_spacing
            group_positions[group] += 1
            bar_width = min(34, cluster_spacing * 0.72)
        else:
            center = left + spacing * (index + group_index * gap_units + 0.5)
        group_centers[group].append(center)
        if value is not None:
            y_value = y_position(value)
            bars.append(
                f"<g><title>{html.escape(detail)}</title><rect "
                f'x="{center - bar_width / 2:.2f}" y="{y_value:.2f}" '
                f'width="{bar_width:.2f}" height="{bottom - y_value:.2f}" '
                f'fill="{colors.get(player_count, "#64748b")}" rx="3"/>'
                f'<text x="{center:.2f}" y="{max(top + 11, y_value - 5):.2f}" '
                f'text-anchor="middle">{value:.1f}{suffix}</text></g>'
            )
        else:
            bars.append(
                f'<g><title>{html.escape(detail)}</title><text x="{center:.2f}" y="232" '
                'text-anchor="middle" class="no-data">N/A</text></g>'
            )
        if baselines is not None:
            baseline_y = y_position(baselines[player_count])
            bars.append(
                f'<line x1="{center - bar_width * 0.65:.2f}" y1="{baseline_y:.2f}" '
                f'x2="{center + bar_width * 0.65:.2f}" y2="{baseline_y:.2f}" '
                'class="svg-baseline"/>'
            )
        bars.append(
            f'<text x="{center:.2f}" y="263" text-anchor="middle" class="tier-label">'
            f"T{html.escape(tier)}</text>"
            + (
                ""
                if group_by_player_count
                else f'<text x="{center:.2f}" y="279" text-anchor="middle">'
                f"{html.escape(player_count)}p</text>"
            )
        )

    if group_by_player_count:
        for player_count, centers in group_centers.items():
            center = sum(centers) / len(centers)
            bars.append(
                f'<text x="{center:.2f}" y="286" text-anchor="middle" '
                f'class="chart-group-label">{html.escape(player_count)} players</text>'
            )

    return (
        f'<svg class="tier-svg" viewBox="0 0 {width} {height}" role="img">'
        + "".join(grid)
        + "".join(bars)
        + "</svg>"
    )


def _score_result_summary(player_count, tiers, counts):
    rows = []
    for tier in tiers:
        key = (player_count, tier)
        cells = []
        for result in ("winning", "losing"):
            sample_count = counts[f"{result}_score_count"][key]
            if sample_count:
                average = counts[f"{result}_score_total"][key] / sample_count
                minimum = counts[f"{result}_score_min"][key]
                maximum = counts[f"{result}_score_max"][key]
                cells.append(
                    f"<strong>{average:.1f} average</strong><br>"
                    f"<span>{minimum:g}&ndash;{maximum:g} range &middot; "
                    f"{sample_count} game{'s' if sample_count != 1 else ''}</span>"
                )
            else:
                cells.append("&mdash;")
        rows.append(
            f"<tr><th>Tier {html.escape(tier)}</th>"
            + "".join(f"<td>{value}</td>" for value in cells)
            + "</tr>"
        )
    return (
        '<div class="score-summary"><table><thead><tr><th>Tier</th>'
        "<th>When this tier wins</th><th>When this tier loses</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _tier_player_count_charts(
    counts,
    scope="Completed training and evaluation games in the selected results history.",
    *,
    heading=True,
):
    games = counts["tier_games_by_player_count"]
    player_counts = ["3", "4", "5"] if games else []
    tiers = sorted(
        {tier for _count, tier in games},
        key=lambda value: (not value.isdigit(), int(value) if value.isdigit() else value),
    )
    baselines = {
        player_count: 100 / int(player_count) if player_count.isdigit() else 0
        for player_count in player_counts
    }
    win_values = []
    score_values = []
    for player_count in player_counts:
        for tier in tiers:
            key = (player_count, tier)
            played = games[key]
            won = counts["tier_wins_by_player_count"][key]
            rate = won / played * 100 if played else None
            if played:
                win_values.append(
                    (
                        tier,
                        player_count,
                        rate,
                        f"Tier {tier}, {player_count} players: "
                        f"{won:.1f} win share / {played} games ({rate:.1f}%)",
                    )
                )
    for player_count in player_counts:
        for tier in tiers:
            key = (player_count, tier)
            score_games = counts["tier_score_games_by_player_count"][key]
            score_total = counts["tier_score_total_by_player_count"][key]
            score = score_total / score_games if score_games else None
            if score_games:
                score_values.append(
                    (
                        tier,
                        player_count,
                        score,
                        f"Tier {tier}, {player_count} players: "
                        f"average score {score:.2f} / {score_games} games",
                    )
                )
    if not win_values:
        return ""
    highest_win_rate = max(
        rate for _tier, _players, rate, _detail in win_values if rate is not None
    )
    win_maximum = _chart_ceiling(highest_win_rate, 10, minimum=40, maximum=100)
    highest_score = max(
        (score for _tier, _players, score, _detail in score_values if score is not None),
        default=1,
    )
    score_maximum = _chart_ceiling(highest_score * 1.15, 5, minimum=5)
    shared = ", ".join(
        f"{player_count}p: {counts['ties_by_player_count'][player_count]}"
        for player_count in player_counts
    )
    summaries = "".join(
        f"<div><h3>{html.escape(player_count)} players</h3>"
        f"{_score_result_summary(player_count, tiers, counts)}</div>"
        for player_count in player_counts
    )
    win_chart = _svg_grouped_bar_chart(
        win_values,
        maximum=win_maximum,
        suffix="%",
        baselines=baselines,
        group_by_player_count=True,
    )
    score_chart = _svg_grouped_bar_chart(
        score_values,
        maximum=score_maximum,
        group_by_player_count=True,
    )
    return (
        '<section class="card tier-performance">'
        + ("<h2>Tier performance by player count</h2>" if heading else "")
        + f"<p class='scope-note'>{html.escape(scope)}</p>"
        "<p>Blue = 3P, green = 4P, orange = 5P. Gray ticks show the matching random-win baseline "
        "(33.3%, 25%, or 20%). Only tiers assigned at that player count are shown. "
        "Rulebook tie-breakers are applied; remaining shared victories split one chart win. "
        f'Shared victories: {html.escape(shared)}.</p><div class="performance-grid"><div>'
        f"<h3>Win percentage</h3>{win_chart}"
        "</div><div><h3>Average final score</h3>"
        f"{score_chart}"
        "</div></div>"
        '<div class="score-results"><h3>Scores when each tier wins or loses</h3>'
        "<p>Each result shows the average score, the lowest-to-highest range, and "
        f'the number of games.</p><div class="score-summary-grid">{summaries}</div></div>'
        "</section>"
    )


def _tier_scope_dashboard(counts):
    scopes = counts.get("tier_scopes", {})
    options = (
        ("training_all", "Training — all stages", "training_all"),
        ("training_fresh", "Training — Fresh", "training_fresh"),
        (
            "evaluation_fresh",
            "Fixed evaluation — Fresh",
            ("evaluation_fresh", counts.get("current_fresh_evaluation_suite_version")),
        ),
        (
            "evaluation_standard",
            "Fixed evaluation — mid/late/end",
            ("evaluation_standard", counts.get("current_evaluation_suite_version")),
        ),
    )
    parts = []
    for key, title, lookup in options:
        chart = _tier_player_count_charts(
            scopes.get(lookup, {field: Counter() for field in TIER_STAT_FIELDS}),
            f"{title}; completed games in the selected results history, all maps and table sizes.",
            heading=False,
        )
        parts.append(
            f'<div data-tier-view="{key}"{" hidden" if key != "training_all" else ""}>{chart or "<p>No completed tier data in this selection.</p>"}</div>'
        )
    choices = "".join(f'<option value="{key}">{title}</option>' for key, title, _ in options)
    return f'<section class="card tier-scope"><h2>Tier performance by player count</h2><label>Tier statistics: <select data-tier-scope>{choices}</select></label>{"".join(parts)}</section>'


def _evaluation_records(map_player_batches):
    records = []
    for (map_value, player_value, batch), entry in sorted(map_player_batches.items()):
        records.append(
            {
                "map": str(map_value),
                "players": str(player_value),
                "batch": batch,
                "games": entry["games"],
                "completed": entry["completed"],
                "random": entry["random"],
                "actions": entry["actions"],
                "allActions": entry["all_actions"],
                "timeouts": entry["timeouts"],
                "lossTotal": entry["loss_total"],
                "lossGames": entry["loss_games"],
                "turnGames": entry["turn_games"],
                "turnTotal": entry["turn_total"],
                "expected": entry["expected"],
                "tierGames": {str(key): value for key, value in entry["tier_games"].items()},
                "tierWins": {str(key): value for key, value in entry["tier_wins"].items()},
                "tierScore": {str(key): value for key, value in entry["tier_score"].items()},
                "tierScoreGames": {
                    str(key): value for key, value in entry["tier_score_games"].items()
                },
                "failureReasons": dict(entry["failure_reasons"]),
                "movementTotals": dict(entry["movement_totals"]),
                "movementGames": dict(entry["movement_games"]),
            }
        )
    return records


def _latest_complete_evaluation_summary(records, map_value="all", player_value="all", limit=10):
    """Aggregate a filtered latest window after identifying globally complete batches."""
    batch_totals = {}
    for record in records:
        target = batch_totals.setdefault(record["batch"], {"games": 0, "expected": 0})
        target["games"] += record["games"]
        target["expected"] = max(target["expected"], record["expected"])
    complete_batches = {
        batch
        for batch, values in batch_totals.items()
        if values["expected"] > 0 and values["games"] >= values["expected"]
    }
    matching = [
        record
        for record in records
        if record["batch"] in complete_batches
        and (map_value == "all" or record["map"] == map_value)
        and (player_value == "all" or record["players"] == player_value)
    ]
    latest_batches = sorted({record["batch"] for record in matching})[-limit:]
    window = [record for record in matching if record["batch"] in latest_batches]
    movement_totals = Counter()
    movement_games = Counter()
    tier_one_games = 0
    tier_one_wins = 0.0
    games = 0
    timeouts = 0
    for record in window:
        games += record["games"]
        timeouts += record["timeouts"]
        tier_one_games += record["tierGames"].get("1", 0)
        tier_one_wins += record["tierWins"].get("1", 0)
        movement_totals.update(record["movementTotals"])
        movement_games.update(record["movementGames"])

    def covered_ratio_to_sum(numerator, denominator_fields):
        if not games or any(
            movement_games[field] != games for field in (numerator, *denominator_fields)
        ):
            return None
        denominator_value = sum(movement_totals[field] for field in denominator_fields)
        return movement_totals[numerator] / denominator_value if denominator_value > 0 else None

    paid_action_games = movement_games["spent_action_count"]
    return {
        "batchCount": len(latest_batches),
        "firstBatch": latest_batches[0] if latest_batches else None,
        "lastBatch": latest_batches[-1] if latest_batches else None,
        "gameCount": games,
        "tierOneWinShare": tier_one_wins / tier_one_games if tier_one_games else None,
        "averagePaidActions": (
            movement_totals["spent_action_count"] / games
            if games and paid_action_games == games
            else None
        ),
        "interactionLimitRate": timeouts / games if games else None,
        "underCapacityMoveRate": covered_ratio_to_sum(
            "under_effective_capacity_moves",
            ("full_effective_capacity_moves", "under_effective_capacity_moves"),
        ),
        **{
            f"move{capacity}FullCapacityRate": covered_ratio_to_sum(
                f"normal_move_capacity_{capacity}_moved_{capacity}",
                (f"normal_move_effective_capacity_{capacity}_moves",),
            )
            for capacity in range(2, 6)
        },
    }


def _evaluation_filter_summaries(records):
    maps = sorted({record["map"] for record in records})
    player_counts = sorted({record["players"] for record in records})
    return {
        f"{map_value}|{player_value}": _latest_complete_evaluation_summary(
            records,
            map_value,
            player_value,
        )
        for map_value in ("all", *maps)
        for player_value in ("all", *player_counts)
    }


def _training_readiness_records(map_player_batches):
    return [
        {
            "map": str(map_value),
            "players": str(player_value),
            "batch": batch,
            "weightedTotals": dict(entry["weighted_totals"]),
            "sampleTotals": dict(entry["sample_totals"]),
        }
        for (map_value, player_value, batch), entry in sorted(map_player_batches.items())
    ]


def _training_turn_dashboard(counts):
    records = [
        {
            "map": str(map_value),
            "players": str(player_value),
            "phase": phase,
            "batch": batch,
            "completed": totals["completed"],
            "turnGames": totals["turn_games"],
            "turnTotal": totals["turn_total"],
        }
        for (map_value, player_value, phase, batch), totals in sorted(
            counts["training_turn_batches"].items()
        )
    ]
    if not records:
        return ""
    data = json.dumps(records, separators=(",", ":")).replace("</", "<\\/")
    return f"""
    <section class="card training-turn-performance">
      <div class="chart-heading">
      <h2>Training — player turns</h2>
      <label>Board: <select data-training-turn-map><option value="all">All maps</option>
      <option value="1">Map 1</option><option value="2">Map 2</option>
      <option value="3">Map 3</option></select></label>
      <label>Players: <select data-training-turn-players><option value="all">All players</option>
      <option value="3">3 players</option><option value="4">4 players</option>
      <option value="5">5 players</option></select></label>
      <label>Starting phase: <select data-training-turn-phase>
      <option value="all">All phases</option><option value="fresh">Fresh</option>
      <option value="early">Early</option><option value="mid">Mid</option>
      <option value="late">Late</option><option value="end">End</option></select></label></div>
      <script type="application/json" data-training-turn-data>{data}</script>
      <div data-training-turn-panel></div>
      <p class="hint">Each point averages completed training games in one batch.
        Compare the same starting phase, map and player count; later starts
        naturally have fewer turns remaining.</p>
    </section>
    """


def _evaluation_dashboard(counts):
    standard_records = _evaluation_records(counts["evaluation_map_player_batches"])
    fresh_records = _evaluation_records(counts["fresh_evaluation_map_player_batches"])
    mixed = counts.get("representation", {}).get("mixed", False)
    datasets = {
        "mixedRepresentations": mixed,
        "standard": {
            "suiteVersion": counts["current_evaluation_suite_version"],
            "records": standard_records,
            "latestSummaries": {} if mixed else _evaluation_filter_summaries(standard_records),
        },
        "fresh": {
            "suiteVersion": counts["current_fresh_evaluation_suite_version"],
            "records": fresh_records,
            "latestSummaries": {} if mixed else _evaluation_filter_summaries(fresh_records),
        },
        "trainingMovementRecords": _training_readiness_records(
            counts["training_movement_readiness_batches"]
        ),
    }
    if not datasets["standard"]["records"] and not datasets["fresh"]["records"]:
        return ""
    evaluation_data = json.dumps(datasets, separators=(",", ":")).replace("</", "<\\/")
    return f"""
    <section class="card evaluation-performance">
      <div class="chart-heading">
      <h2 data-evaluation-title>Evaluation — Fresh</h2>
      <label>Evaluation type: <select data-evaluation-type>
      <option value="fresh" selected>Fresh</option>
      <option value="standard">Standard</option></select></label>
      <label>Board: <select data-evaluation-map><option value="all">All maps</option>
      <option value="1">Map 1</option><option value="2">Map 2</option>
      <option value="3">Map 3</option></select></label>
      <label>Players: <select data-evaluation-players><option value="all">All players</option>
      <option value="3">3 players</option><option value="4">4 players</option>
      <option value="5">5 players</option></select></label></div>
      <script type="application/json" data-evaluation-data>{evaluation_data}</script>
      <div data-evaluation-panel></div>
      <p class="hint">Each point summarizes one batch of fixed evaluation positions.
        Use the filters to compare evaluation types, boards, and player counts.</p>
    </section>
    """


def _representation_scope(counts, row_count=0, source_path=""):
    scope = counts.get("representation", {})
    if not scope:
        return ""
    inventory = scope["inventory"]
    selected = scope["selected"]
    entry = inventory.get(selected, {})
    if scope["mixed"]:
        label = "Mixed historical results — not directly comparable"
    elif entry:
        span = (
            f"batch #{entry['first']}"
            if entry["first"] == entry["last"]
            else f"batches {entry['first']}–{entry['last']}"
        )
        label = f"Current results: {span}"
        if selected != scope["latest"]:
            label = f"Selected historical results: {span}"
    else:
        label = "No recorded results"
    cohorts = "<br>".join(
        f"{html.escape(key)}: batches {entry['first']}–{entry['last']} ({entry['rows']:,} rows)"
        for key, entry in inventory.items()
    )
    technical = (
        "Mixed historical overview (not current-model measurements)"
        if scope["mixed"]
        else selected or "No recorded representation"
    )
    assisted_tiers = (
        '<p class="hint">Tier outcomes include planner or adaptive-policy assistance; '
        "they are not pure Q-only tier results.</p>"
        if any(
            ":route-planning-" in key
            for key in (inventory if scope["mixed"] else (selected or "",))
        )
        else ""
    )
    return (
        f"<p><strong>{html.escape(label)}</strong> · {scope['selected_rows']:,} selected records.</p>"
        f"{assisted_tiers}"
        '<details class="scope-details"><summary>Model and results history</summary>'
        f"<p>{row_count:,} total CSV records: {html.escape(str(source_path))}</p>"
        f"<p><strong>Representation:</strong> {html.escape(technical)}. "
        "Key: layout : owner input : canonical posts : action-selection protocol : wide (if used) : reward attribution (if revised) : route planning (if enabled).</p>"
        f'<p class="hint">Available history:<br>{cohorts}. '
        "Use --representation KEY to view one cohort, or --representation all for mixed history.</p></details>"
    )


def _earned_upgrade_batch_graph(counts, run_type):
    records = sorted(
        (batch, record)
        for (kind, batch), record in counts.get("earned_upgrade_batches", {}).items()
        if kind == run_type
    )
    if not records:
        return ""
    labels = (*EARNED_UPGRADE_ABILITIES, "all upgrades")
    colors = ("#60a5fa", "#4ade80", "#eab308", "#c084fc", "#fb923c", "#f8fafc")
    points = []
    for batch, record in records:
        averages = [value / record["player_games"] for value in record["totals"]]
        points.append((batch, (*averages, sum(averages))))
    maximum = max(1, math.ceil(max(values[-1] for _, values in points)))
    start, end = points[0][0], points[-1][0]
    width, height, left, right, top, bottom = 1000, 260, 55, 980, 18, 220
    svg = []
    for fraction in (0, 0.25, 0.5, 0.75, 1):
        y = bottom - fraction * (bottom - top)
        svg.append(
            f'<line x1="{left}" x2="{right}" y1="{y}" y2="{y}" class="svg-grid"/>'
            f'<text x="{left - 7}" y="{y + 4}" text-anchor="end">{fraction * maximum:.2f}</text>'
        )
    for index, (label, color) in enumerate(zip(labels, colors)):
        coords = []
        for batch, values in points:
            x = left + (right - left) * (batch - start) / max(1, end - start)
            y = bottom - (bottom - top) * values[index] / maximum
            coords.append(f"{x:.2f},{y:.2f}")
            svg.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2" fill="{color}">'
                f"<title>Batch {batch}: {label.title()} {values[index]:.2f}/player-game</title></circle>"
            )
        svg.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="1.5" '
            f'points="{" ".join(coords)}"/>'
        )
    svg.append(f'<text x="{left}" y="242">Batch {start}</text>')
    if end != start:
        svg.append(f'<text x="{right}" y="242" text-anchor="end">Batch {end}</text>')
    legend = " · ".join(
        f'<span style="color:{color}">{label.title()}</span>'
        for label, color in zip(labels, colors)
    )
    return (
        "<h4>All-stage ability averages by batch</h4>"
        f'<p class="hint">{legend}</p><svg class="tier-svg" viewBox="0 0 {width} {height}" '
        f'role="img">{"".join(svg)}</svg>'
    )


def _fresh_upgrade_trend(points):
    """Least-squares fit across recorded batch numbers, not a rolling average."""
    if len(points) < 2:
        return ()
    mean_x = statistics.fmean(batch for batch, _, _ in points)
    mean_y = statistics.fmean(value for _, value, _ in points)
    variance = sum((batch - mean_x) ** 2 for batch, _, _ in points)
    if not variance:
        return ()
    slope = sum((batch - mean_x) * (value - mean_y) for batch, value, _ in points) / variance
    return tuple(
        (batch, mean_y + slope * (batch - mean_x)) for batch in (points[0][0], points[-1][0])
    )


def _fresh_upgrade_player_count_graph(counts):
    """One comparable series per table size, excluding evaluation and other stages."""
    records = counts.get("fresh_earned_upgrade_batches", {})
    points = {
        n: [
            (batch, record["upgrades"] / (n * record["games"]), record["games"])
            for (batch, size), record in sorted(records.items())
            if size == n
        ]
        for n in (3, 4, 5)
    }
    title = "Fresh training: average earned upgrades per player, by player count"
    if not records:
        return f"<h3>{title}</h3><p>No measured Fresh training games in this selection.</p>"
    trends = {n: _fresh_upgrade_trend(values) for n, values in points.items()}
    batches = sorted({batch for values in points.values() for batch, _, _ in values})
    y_values = [value for values in points.values() for _, value, _ in values]
    y_values.extend(value for trend in trends.values() for _, value in trend)
    minimum = min(0, math.floor(min(y_values)))
    maximum = max(1, math.ceil(max(y_values)))
    left, right, top, bottom = 62, 972, 24, 240
    start, end = batches[0], batches[-1]

    def x(batch):
        return left + (right - left) * (batch - start) / max(1, end - start)

    def y(value):
        return bottom - (bottom - top) * (value - minimum) / (maximum - minimum)

    svg = []
    for fraction in (0, 0.25, 0.5, 0.75, 1):
        value = minimum + fraction * (maximum - minimum)
        yy = y(value)
        svg.append(
            f'<line x1="{left}" x2="{right}" y1="{yy:.2f}" y2="{yy:.2f}" class="svg-grid"/>'
            f'<text x="{left - 7}" y="{yy + 4:.2f}" text-anchor="end">{value:.2f}</text>'
        )
    # At most seven evenly spaced observed batch labels; every point is retained.
    indices = sorted({round(i * (len(batches) - 1) / 6) for i in range(7)})
    for i in indices:
        batch = batches[i]
        svg.append(f'<text x="{x(batch):.2f}" y="260" text-anchor="middle">{batch}</text>')
    svg.append('<text x="517" y="280" text-anchor="middle">Training batch</text>')
    legend = []
    for n, color in zip((3, 4, 5), ("#60a5fa", "#4ade80", "#fb923c")):
        values = points[n]
        if not values:
            legend.append(f'<span style="color:{color}">{n}P: no measured games</span>')
            continue
        batch, value, games = values[-1]
        legend.append(
            f'<span style="color:{color}">{n}P: {value:.2f} (batch {batch}, {games} games)</span>'
        )
        if trends[n]:
            (a, av), (b, bv) = trends[n]
            svg.append(
                f'<line class="fresh-upgrade-trend" data-player-count="{n}" '
                f'x1="{x(a):.2f}" y1="{y(av):.2f}" x2="{x(b):.2f}" y2="{y(bv):.2f}" '
                f'stroke="{color}" stroke-width="2" stroke-dasharray="8 5"/>'
            )
        svg.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2" '
            f'points="{" ".join(f"{x(batch):.2f},{y(value):.2f}" for batch, value, _ in values)}"/>'
        )
        for batch, value, games in values:
            svg.append(
                f'<circle class="fresh-upgrade-point" data-player-count="{n}" '
                f'cx="{x(batch):.2f}" cy="{y(value):.2f}" r="4" fill="{color}">'
                f"<title>Batch {batch}: {n}P — {value:.2f} upgrades/player ({games} games)</title></circle>"
            )
    return (
        f"<h3>{title}</h3>"
        '<p class="hint">Actual independently earned ability upgrades divided by player seats. '
        "Solid lines = batch averages; dashed lines = straight least-squares trend (two or more batches). "
        "Hover over points for exact averages and game counts. Unknown games are excluded; measured zero counts.</p>"
        f'<p class="tier-legend">{" · ".join(legend)}</p>'
        f'<svg class="tier-svg" id="fresh-upgrades-by-player-count" viewBox="0 0 1000 290" '
        f'role="img" aria-label="{title}">{"".join(svg)}</svg>'
    )


def _earned_upgrades_dashboard(counts):
    """Separate actual training and evaluation advancements, with denominators and coverage."""
    groups = counts.get("earned_upgrade_groups", {})
    coverage = counts.get("earned_upgrade_coverage", {})
    panels = []
    stage_order = {
        stage: index for index, stage in enumerate(("fresh", "early", "mid", "late", "end"))
    }
    headings = "".join(f"<th>{ability.title()}</th>" for ability in EARNED_UPGRADE_ABILITIES)
    for run_type in ("training", "evaluation"):
        known = coverage.get((run_type, "known"), 0)
        unknown = coverage.get((run_type, "unknown"), 0)
        if not known:
            panels.append(
                f"<h3>{run_type.title()}</h3><p>No measured completed games "
                f"({unknown:,} historical/unknown).</p>"
            )
            continue
        overall = groups[run_type, "overall", "all", "All players"]
        maximum = max(1, *overall["totals"])
        bars = "".join(
            f'<tr><td>{ability.title()}</td><td><div class="bar" style="width:'
            f'{100 * total / maximum:.3f}%"></div></td><td>{total:,}</td>'
            f"<td>{total / overall['player_games']:.2f}</td></tr>"
            for ability, total in zip(EARNED_UPGRADE_ABILITIES, overall["totals"])
        )
        sections = []
        for group, title in (
            ("stage", "Upgrades by starting stage"),
            ("tier", "By tier"),
            ("seat", "By player seat"),
            ("stage_tier", "By starting stage and tier"),
            ("stage_seat", "By starting stage and player seat"),
        ):
            rows = []
            keys = sorted(
                (key for key in groups if key[:2] == (run_type, group)),
                key=lambda key: (stage_order.get(key[2], 99), key[2], key[3]),
            )
            for key in keys:
                _, _, stage, label = key
                record = groups[key]
                games = record["player_games"]
                totals = record["totals"]

                def cell(total):
                    return f"<td><strong>{total / games:.2f} avg</strong><br><span>{total:,} total</span></td>"

                cells = "".join(cell(n) for n in totals)
                name = f"{stage.title()} · {label}" if group.startswith("stage_") else label
                rows.append(
                    f"<tr><td>{html.escape(name)}</td><td>{games:,}</td>"
                    f"{cells}{cell(sum(totals))}</tr>"
                )
            sections.append(
                f'<details class="diagnostic-section"><summary>{title}</summary>'
                f'<div class="score-summary"><table><thead><tr><th>Group</th>'
                f"<th>Players counted</th>{headings}<th>All upgrades</th></tr></thead>"
                f"<tbody>{''.join(rows)}</tbody></table></div></details>"
            )
        panels.append(
            f"<h3>{run_type.title()}</h3>"
            f"<p>Measured {known:,} completed games; {unknown:,} historical/unknown excluded. "
            f"{overall['player_games']:,} players counted across those games.</p>"
            f"<table><thead><tr><th>Ability</th><th>Total graph</th><th>Total</th>"
            f"<th>Average per player</th></tr></thead><tbody>{bars}</tbody></table>"
            f"<p>Total independently earned upgrades: {sum(overall['totals']):,}. "
            "Each cell shows upgrades per player (top) and the total (bottom). "
            "Each player in each game counts once, even if they earn no upgrades.</p>"
            + _earned_upgrade_batch_graph(counts, run_type)
            + "".join(sections)
        )
    return (
        '<section class="card"><h2>Earned upgrades by ability</h2>'
        "<p>Advances earned during play, including a 3→3 Actions step and "
        "bonus-marker upgrades. Starting upgrades and forced lesson actions are excluded. "
        "Zero means measured no advances; unknown historical games are not counted. "
        "Stage is the starting board stage, not when the upgrade occurred.</p>"
        + _fresh_upgrade_player_count_graph(counts)
        + "".join(panels)
        + "</section>"
    )


def build_dashboard(row_count, series, counts, source_path):
    charts = "".join(
        _chart(
            f"chart-{index}",
            title,
            series[column, "training"].points,
            (),
            series["rolling_median_50", "training"].points if column == "latest_loss" else (),
        )
        for index, (column, title) in enumerate(CHART_COLUMNS)
    )
    summary = _dashboard_summary(counts)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Hansa training results</title><style>
body {{ margin: 0 auto; max-width: 1100px; padding: 24px; color: #e2e8f0;
font-family: system-ui, sans-serif; background: #0f172a; color-scheme:dark; }}
.card,.summary {{ background:#1e293b; margin:16px 0; padding:16px; border-radius:10px;
border:1px solid #334155; box-shadow:0 4px 14px #02061780; }} .summaries {{ display:grid;
grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; }}
.summaries .summary {{ margin:0; }} h1,h2 {{ margin:0 0 12px; }} h2 {{ font-size:17px; }}
canvas {{ width:100%; display:block; }} .chart {{ position:relative; }}
.chart-heading {{ display:flex; justify-content:space-between; gap:12px; flex-wrap:wrap; }}
button {{ padding:6px 10px; margin-left:5px; color:#e2e8f0; border:1px solid #475569;
border-radius:6px; background:#334155; cursor:pointer; }}
button:hover {{ background:#475569; }}
select {{ padding:6px 28px 6px 8px; color:#e2e8f0; border:1px solid #475569;
border-radius:6px; background:#334155; }}
.statistics {{ display:flex; flex-wrap:wrap; align-items:stretch; gap:8px; margin-bottom:8px; }}
.statistics div {{ flex:0 1 max-content; min-width:88px; max-width:210px; background:#0f172a;
padding:7px 10px; border-radius:5px; }}
.statistics strong,.statistics span {{ display:block; }} .statistics strong {{ font-size:11px;
color:#94a3b8; }} .tooltip {{ position:absolute; pointer-events:none; background:#020617;
color:#f8fafc; border:1px solid #475569; padding:7px 9px; border-radius:5px;
font-size:12px; z-index:2; }}
.hint {{ margin:4px 0 0; color:#94a3b8; font-size:12px; }}
.chart-legend {{ margin:4px 0; font-size:12px; }} .chart-legend span {{ margin-right:16px; }}
.loss-key {{ color:#60a5fa; }} .range-key {{ color:#94a3b8; }}
.median-key {{ color:#4ade80; }} .trend-key {{ color:#c084fc; }}
table {{ width:100%; border-collapse:collapse; }} td {{ padding:4px; border-bottom:1px solid #334155; }}
td:last-child {{ text-align:right; }} .legend span {{ margin-right:18px; }}
.bar {{ height:14px; background:#22c55e; min-width:2px; }} th {{ text-align:left; }}
.performance-grid {{ display:grid; grid-template-columns:1fr; gap:24px; }}
.performance-grid h3 {{ margin:0 0 8px; font-size:14px; }}
.tier-svg {{ width:100%; height:auto; }} .tier-svg text {{ font:11px system-ui; fill:#cbd5e1; }}
.tier-svg .tier-label {{ font-weight:600; }} .svg-grid {{ stroke:#475569; stroke-width:1; }}
.svg-x-grid {{ stroke:#334155; stroke-width:1; }}
.svg-baseline {{ stroke:#94a3b8; stroke-width:2; stroke-dasharray:8 5; }}
.tier-legend {{ margin:2px 0 0; font-size:12px; }} .tier-legend span {{ margin-right:18px; }}
.win-rate-key {{ color:#60a5fa; }} .random-key {{ color:#fb923c; }}
.score-summary {{ overflow-x:auto; margin-top:18px; }} .score-summary th,
.score-summary td {{ text-align:center; white-space:nowrap; }}
.score-results {{ margin-top:24px; }} .score-results > h3 {{ margin-bottom:4px; }}
.score-results > p {{ margin-top:0; }} .score-summary-grid {{ display:grid;
grid-template-columns:1fr; gap:20px; margin-top:18px; }}
.score-summary-grid > div > h3 {{ margin:0 0 8px; }}
.score-summary-grid .score-summary {{ margin-top:0; overflow-x:auto; }}
.tier-svg .no-data {{ fill:#94a3b8; font-size:9px; }}
.evaluation-chart {{ margin-top:24px; padding-top:18px; border-top:1px solid #334155; }}
.evaluation-chart h3 {{ margin:0 0 4px; }}
.evaluation-warning {{ color:#fecaca; background:#450a0a; padding:10px; border-radius:6px; }}
.evaluation-success {{ color:#bbf7d0; background:#052e16; padding:10px; border-radius:6px; }}
.scope-note {{ color:#94a3b8; font-size:12px; margin-top:-4px; }}
.latest-window {{ margin:18px 0 8px; padding:14px; background:#172033; border-radius:8px;
border:1px solid #334155; }} .latest-window h3 {{ margin:0 0 4px; }}
.latest-window-statistics {{ margin-top:12px; }}
.evaluation-group {{ margin-top:24px; padding-top:18px; border-top:1px solid #475569; }}
.evaluation-group > h3 {{ margin:0 0 4px; font-size:18px; }}
.diagnostic-section {{ margin-top:24px; padding:12px 14px; border:1px solid #475569;
border-radius:8px; background:#172033; }}
.diagnostic-section summary {{ cursor:pointer; font-weight:700; font-size:16px; }}
.optimization-heading p {{ margin-bottom:0; }}
.compact-summary {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; }}
.compact-summary div {{ background:#0f172a; padding:12px; border-radius:6px; }}
.compact-summary strong,.compact-summary span {{ display:block; }}
.compact-summary strong {{ color:#94a3b8; font-size:12px; }}
.compact-summary span {{ font-size:22px; font-weight:700; margin-top:3px; }}
.compact-summary p {{ grid-column:1/-1; margin:0; }}
.overview-controls {{ display:flex; flex-wrap:wrap; gap:12px; align-items:end; }}
.overview-controls label {{ display:flex; flex-direction:column; gap:4px; font-size:13px; }}
.overview-controls select {{ max-width:100%; }} .card > summary,.scope-details > summary {{ cursor:pointer; font-weight:600; }}
.tier-scope .tier-performance {{ margin:10px 0 0; padding:0; border:0; background:transparent; box-shadow:none; }}
.tier-scope label {{ display:block; margin-bottom:8px; }}
.scope-details {{ color:#94a3b8; font-size:12px; overflow-wrap:anywhere; }}
@media (max-width:620px) {{ .compact-summary {{ grid-template-columns:1fr; }} }}
</style></head><body>
<h1>Hansa training results</h1>
{_representation_scope(counts, row_count, source_path)}

{summary}
{_tier_scope_dashboard(counts)}
{overview_html(counts)}
<details class="card"><summary>Detailed upgrade breakdowns</summary>{_earned_upgrades_dashboard(counts)}</details>
<details class="card"><summary>Detailed training statistics</summary>{_training_turn_dashboard(counts)}</details>
<details class="card"><summary>Detailed evaluation and movement diagnostics</summary>{_evaluation_dashboard(counts)}</details>
<details class="card optimization-heading"><summary>Optimization diagnostics</summary>
<p>Raw loss helps monitor optimization, not playing strength.</p>{charts}</details>
<script>{OVERVIEW_SCRIPT}</script>
<script>{DASHBOARD_SCRIPT}</script></body></html>"""  # noqa: E501 - Embedded CSS/HTML.


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Results CSV path (default: current wide model)")
    parser.add_argument("--output", type=Path, help="HTML output path (default: next to input CSV)")
    parser.add_argument(
        "--representation",
        default="latest",
        help="latest (default), all (mixed history), or layout:owner:posts:protocol",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=750,
        help="maximum visible groups per line chart (default: 750)",
    )
    parser.add_argument("--open", action="store_true", help="open the finished chart in a browser")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.max_points < 10:
        raise SystemExit("--max-points must be at least 10")
    if args.input is None:
        try:
            args.input = verify_default_results(DEFAULT_INPUT)
        except (OSError, ValueError) as error:
            raise SystemExit(str(error)) from error
    if not args.input.is_file():
        raise SystemExit(f"Results file not found: {args.input}")
    row_count, series, counts = read_results(args.input, args.max_points, args.representation)
    if args.output is None:
        args.output = args.input.with_name(DEFAULT_OUTPUT.name)
    dashboard = build_dashboard(row_count, series, counts, args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(dashboard, encoding="utf-8")
    print(f"Charted {row_count:,} rows: {args.output.resolve()}")
    if args.open:
        webbrowser.open(args.output.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
