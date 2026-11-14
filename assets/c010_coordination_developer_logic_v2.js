/* Pure state/serialization logic, shared by offline UI and Node contract checks. */
(function (root) {
  'use strict';
  const choices = ['A', 'B', 'tie', 'cannot_judge'];
  const reasons = ['no_clear_cue', 'technical', 'task', 'other'];
  const technicalKinds = ['load', 'decode', 'freeze', 'audio', 'display', 'other'];
  const motionKinds = ['jitter', 'jump', 'too_little_motion', 'unnatural_pose', 'occlusion', 'other'];
  const copy = x => JSON.parse(JSON.stringify(x));
  const blankObservation = () => ({kinds: [], notes: '', side: 'unspecified', at_seconds: null});
  function validObservation(value, allowed, seconds) {
    return value && Array.isArray(value.kinds) && value.kinds.every(k => allowed.includes(k)) &&
      new Set(value.kinds).size === value.kinds.length && typeof value.notes === 'string' && value.notes.length <= 500 &&
      ['A', 'B', 'both', 'unspecified'].includes(value.side) &&
      (value.at_seconds === null || (typeof value.at_seconds === 'number' && Number.isFinite(value.at_seconds) && value.at_seconds >= 0 && value.at_seconds <= seconds)) &&
      (value.kinds.length > 0 || (!value.notes.trim() && value.side === 'unspecified' && value.at_seconds === null));
  }
  function makeState() { return {full_playbacks: 0, media_errors: 0, invalid_attempts: 0, attempt: null}; }
  function beginAttempt(state) {
    if (state.media_errors || state.full_playbacks >= 3) return false;
    state.attempt = {invalid: false};
    return true;
  }
  function invalidateAttempt(state) { if (state.attempt) state.attempt.invalid = true; }
  function mediaError(state) { state.media_errors++; invalidateAttempt(state); }
  function finishAttempt(state, ended, ranges, seconds, rate) {
    const attempt = state.attempt;
    state.attempt = null; // A duplicate ended event must not increment the count.
    const complete = ranges.length === 1 && ranges[0][0] <= 0.05 && ranges[0][1] >= seconds - 0.1;
    const accepted = !!attempt && !attempt.invalid && ended && complete && rate === 1 && !state.media_errors && state.full_playbacks < 3;
    if (accepted) state.full_playbacks++;
    else if (attempt) state.invalid_attempts++;
    return accepted;
  }
  function validResponse(row, state, duration) {
    if (!choices.includes(row.choice) || !validObservation(row.technical_issue, technicalKinds, duration) ||
        !validObservation(row.motion_quality_observations, motionKinds, duration)) return false;
    if (row.choice === 'cannot_judge' ? !reasons.includes(row.cannot_judge_reason) : row.cannot_judge_reason !== null) return false;
    const technical = state.media_errors > 0 || row.technical_issue.kinds.length > 0;
    if (row.cannot_judge_reason === 'technical' && !technical) return false;
    return state.full_playbacks >= 1 || (technical && row.choice === 'cannot_judge' && row.cannot_judge_reason === 'technical');
  }
  function storeResponse(answers, trial, state, form) {
    if (!validResponse(form, state, trial.duration_seconds)) return false;
    answers.set(trial.trial_id, {trial_id: trial.trial_id, media_sha256: trial.sha256,
      choice: form.choice, cannot_judge_reason: form.cannot_judge_reason,
      technical_issue: copy(form.technical_issue), motion_quality_observations: copy(form.motion_quality_observations),
      full_playbacks: state.full_playbacks, media_errors: state.media_errors});
    return true;
  }
  function exportPayload(manifest, sessionId, answers, states, origin = 'developer_feedback') {
    const responses = manifest.trials.filter(t => answers.has(t.trial_id)).map(t => {
      const row = copy(answers.get(t.trial_id)), state = states.get(t.trial_id);
      row.full_playbacks = state.full_playbacks; row.media_errors = state.media_errors;
      return row;
    });
    const logs = manifest.trials.filter(t => {
      const s = states.get(t.trial_id);
      return answers.has(t.trial_id) || s.full_playbacks || s.media_errors || s.invalid_attempts;
    }).map(t => { const s = states.get(t.trial_id); return {trial_id: t.trial_id, full_playbacks: s.full_playbacks, media_errors: s.media_errors, invalid_attempts: s.invalid_attempts}; });
    return {package_id: manifest.package_id, version: 2, mode: 'developer_feedback', protocol_sha256: manifest.protocol_sha256,
      session_id: sessionId, data_origin: origin, responses, client_observations: logs};
  }
  const api = {choices, reasons, technicalKinds, motionKinds, blankObservation, validObservation, makeState,
    beginAttempt, invalidateAttempt, mediaError, finishAttempt, validResponse, storeResponse, exportPayload};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.EvaluationV2 = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
