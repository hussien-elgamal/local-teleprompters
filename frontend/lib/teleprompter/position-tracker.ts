export type ScriptToken = {
  /** Original token as it appears in the script, including attached punctuation. */
  raw: string;
  /** Whitespace that preceded this token (for re-rendering with correct spacing). */
  leading: string;
  /** Normalized lowercase form used for matching (letters + digits only). */
  norm: string;
  /** Index into the `tokens` array; equivalent to position within the script. */
  index: number;
};

export type TrackerState = {
  cursor: number;
  consumedSpokenCount: number;
  /** Count of consecutive spoken words that failed to advance the cursor. Used
   *  to trigger a global re-anchor when the user reads from somewhere else. */
  missStreak: number;
};

export const INITIAL_TRACKER_STATE: TrackerState = {
  cursor: 0,
  consumedSpokenCount: 0,
  missStreak: 0,
};

export const DEFAULT_LOOKAHEAD = 18;

/** Maximum jump from the current cursor allowed on a single-word (unconfirmed) match. */
const NEAR_JUMP = 2;

/** When searching behind a far match for a bigram-confirming previous-word match. */
const BIGRAM_WINDOW = 3;

/** Consecutive spoken-word misses before we try a global re-anchor. */
const REANCHOR_MISS_THRESHOLD = 4;

/** Recent spoken-word tail used to score re-anchor candidates. */
const REANCHOR_WINDOW = 6;

/** Minimum matches (out of REANCHOR_WINDOW) required to commit a re-anchor. */
const REANCHOR_MIN_MATCHES = 3;

/**
 * A token is a maximal run of letters/digits. Anything else (whitespace,
 * punctuation, hyphens, apostrophes) is treated as a separator and folded
 * into the *next* token's `leading` for rendering. This way "human.systems"
 * (no space — common conformer artifact) and "follow-up" both split into
 * two flat matchable tokens, while the displayed script still looks the
 * same because `leading` carries the original separator characters.
 */
const WORD_TOKEN_RE = /([^\p{L}\p{N}]*)([\p{L}\p{N}]+)/gu;
const WORD_ONLY_RE = /[\p{L}\p{N}]+/gu;

export function tokenizeScript(text: string): ScriptToken[] {
  const tokens: ScriptToken[] = [];
  let match: RegExpExecArray | null;
  let index = 0;
  let lastEnd = 0;
  WORD_TOKEN_RE.lastIndex = 0;
  while ((match = WORD_TOKEN_RE.exec(text)) !== null) {
    const [, leading, raw] = match;
    if (!raw) continue;
    tokens.push({
      raw,
      leading: leading ?? '',
      norm: raw.toLowerCase(),
      index: index++,
    });
    lastEnd = WORD_TOKEN_RE.lastIndex;
  }
  // Any trailing punctuation/whitespace after the final word goes onto that
  // word's `raw` so the rendered script reproduces the original text exactly.
  if (tokens.length > 0 && lastEnd < text.length) {
    const last = tokens[tokens.length - 1];
    tokens[tokens.length - 1] = { ...last, raw: last.raw + text.slice(lastEnd) };
  }
  return tokens;
}

export function tokenizeSpoken(text: string): string[] {
  return text.toLowerCase().match(WORD_ONLY_RE) ?? [];
}

/**
 * Advance the tracker's cursor through the script to match newly-spoken words.
 * Forward-only under normal conditions. To avoid stopwords yanking the cursor
 * far ahead, big jumps require bigram confirmation: the spoken word before `w`
 * must also match a script word within a few positions back of the match.
 *
 * When the user re-reads an earlier paragraph (or skips to a different part of
 * the script), forward matching produces a streak of misses. After
 * REANCHOR_MISS_THRESHOLD in a row we run a global scan for the best multi-word
 * alignment and jump there — which handles both rewinding and jumping ahead.
 */
export function advanceTracker(
  state: TrackerState,
  scriptTokens: ScriptToken[],
  spokenWords: string[],
  opts: { lookahead?: number } = {}
): TrackerState {
  const lookahead = opts.lookahead ?? DEFAULT_LOOKAHEAD;

  // Spoken words array may have shrunk (provider revised an interim
  // transcript). Don't reprocess older words; just rebase the consumed count.
  const safeConsumed = Math.min(state.consumedSpokenCount, spokenWords.length);
  if (safeConsumed >= spokenWords.length) {
    if (safeConsumed === state.consumedSpokenCount) return state;
    return { ...state, consumedSpokenCount: safeConsumed };
  }

  let cursor = state.cursor;
  let missStreak = state.missStreak;

  for (let i = safeConsumed; i < spokenWords.length; i++) {
    const w = spokenWords[i];
    const prev = i > 0 ? spokenWords[i - 1] : null;

    const forward = findForwardMatch(scriptTokens, cursor, lookahead, w, prev);
    if (forward >= 0) {
      cursor = forward;
      missStreak = 0;
      continue;
    }

    missStreak++;
    if (missStreak >= REANCHOR_MISS_THRESHOLD) {
      const recent = spokenWords.slice(Math.max(0, i + 1 - REANCHOR_WINDOW), i + 1);
      const reanchored = findBestGlobalAnchor(scriptTokens, recent);
      if (reanchored !== null) {
        cursor = reanchored;
        missStreak = 0;
      }
    }
  }

  return { cursor, consumedSpokenCount: spokenWords.length, missStreak };
}

/** Try to match `w` forward from `cursor`; returns new cursor (one past match) or -1. */
function findForwardMatch(
  scriptTokens: ScriptToken[],
  cursor: number,
  lookahead: number,
  w: string,
  prev: string | null
): number {
  const nearEnd = Math.min(cursor + NEAR_JUMP + 1, scriptTokens.length);
  for (let j = cursor; j < nearEnd; j++) {
    if (wordsMatch(scriptTokens[j].norm, w)) return j + 1;
  }

  // Far match needs bigram confirmation from the prior spoken word.
  if (!prev) return -1;
  const farEnd = Math.min(cursor + lookahead, scriptTokens.length);
  for (let j = cursor + NEAR_JUMP + 1; j < farEnd; j++) {
    if (!wordsMatch(scriptTokens[j].norm, w)) continue;
    const backStart = Math.max(cursor, j - BIGRAM_WINDOW);
    for (let k = j - 1; k >= backStart; k--) {
      if (wordsMatch(scriptTokens[k].norm, prev)) return j + 1;
    }
  }
  return -1;
}

/**
 * Scan the whole script for the best alignment of the trailing spoken-word
 * window. Each candidate script position p scores by how many of the last N
 * spoken words match nearby (with small gap tolerance). Breaks ties by smallest
 * distance from the end of the matched span, keeping alignments tight.
 */
function findBestGlobalAnchor(scriptTokens: ScriptToken[], recent: string[]): number | null {
  if (recent.length < 2) return null;
  const lastIdx = recent.length - 1;

  let bestScore = 0;
  let bestP = -1;

  for (let p = 0; p < scriptTokens.length; p++) {
    if (!wordsMatch(scriptTokens[p].norm, recent[lastIdx])) continue;

    let score = 1;
    for (let k = 1; k <= lastIdx; k++) {
      const target = recent[lastIdx - k];
      const low = Math.max(0, p - k - 2);
      const high = p - k + 1;
      for (let q = high; q >= low; q--) {
        if (q < 0 || q >= p) continue;
        if (wordsMatch(scriptTokens[q].norm, target)) {
          score++;
          break;
        }
      }
    }

    if (score > bestScore) {
      bestScore = score;
      bestP = p;
    }
  }

  return bestScore >= REANCHOR_MIN_MATCHES && bestP >= 0 ? bestP + 1 : null;
}

/**
 * Skip the existing spoken backlog without advancing the cursor.
 * Used on resume-from-pause so the cursor picks up from the current moment.
 */
export function skipBacklog(state: TrackerState, spokenWords: string[]): TrackerState {
  if (state.consumedSpokenCount === spokenWords.length) return state;
  return { ...state, consumedSpokenCount: spokenWords.length };
}

/** Snap the cursor to a specific script word (e.g. from a double-click).
 *  Rebases the spoken-word backlog so the existing buffer won't yank us back. */
export function setCursor(state: TrackerState, index: number, spokenCount: number): TrackerState {
  return {
    cursor: Math.max(0, index),
    consumedSpokenCount: spokenCount,
    missStreak: 0,
  };
}

function wordsMatch(a: string, b: string): boolean {
  if (a === b) return true;
  if (!a || !b) return false;

  // Fuzzy only for longer words. Short-word fuzzy matches (e.g. "the" ~ "then")
  // were the main driver of the cursor yanking around on common filler words.
  if (a.length >= 5 && b.length >= 5 && Math.abs(a.length - b.length) <= 2) {
    if (editDistanceAtMost(a, b, 1)) return true;
  }
  return false;
}

/** Iterative Wagner–Fischer bounded by `limit`; returns true if distance <= limit. */
function editDistanceAtMost(a: string, b: string, limit: number): boolean {
  if (Math.abs(a.length - b.length) > limit) return false;
  const rows = a.length + 1;
  const cols = b.length + 1;
  let prev = new Array(cols);
  let curr = new Array(cols);
  for (let j = 0; j < cols; j++) prev[j] = j;
  for (let i = 1; i < rows; i++) {
    curr[0] = i;
    let rowMin = curr[0];
    for (let j = 1; j < cols; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      curr[j] = Math.min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost);
      if (curr[j] < rowMin) rowMin = curr[j];
    }
    if (rowMin > limit) return false;
    [prev, curr] = [curr, prev];
  }
  return prev[cols - 1] <= limit;
}
