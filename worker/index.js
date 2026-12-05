/**
 * Kaggle pool coordinator.
 *
 * One holder at a time. Every machine asks before it keeps a GPU session:
 *   POST /claim   {machine, port, url}        -> {ok:true} if this machine may serve
 *   POST /beat    {machine, running}          -> {stop:bool, holder, reason, usage}
 *   POST /release {machine}                   -> clears the holder if it is this machine
 *   GET  /state                               -> pool state + per-machine weekly usage
 *
 * Rules:
 *  - window 04:00-23:00 Asia/Shanghai (configurable), outside it nobody may run
 *  - a holder keeps the session for max_hours, then must release
 *  - any machine may claim when the pool is free
 *  - every beat with running=true accrues GPU hours for that machine, so keeper.py can
 *    stop applying once an account nears Kaggle's 30 h/week quota
 */

const WINDOW_START_MIN = 4 * 60;
const WINDOW_END_MIN = 23 * 60;
const MAX_SESSION_MS = 7 * 3600 * 1000;
const IDLE_RELEASE_MS = 20 * 60 * 1000; // holder that stops beating for 20 min loses the slot

const BJ_OFFSET_MIN = 8 * 60;
const MACHINES = ["A", "B", "C", "D", "E"];
const MAX_BEAT_GAP_MS = 5 * 60 * 1000; // a beat can never credit more than 5 min of GPU time

function bjNow(nowMs) {
  const d = new Date(nowMs + BJ_OFFSET_MIN * 60 * 1000);
  return { minutes: d.getUTCHours() * 60 + d.getUTCMinutes(), date: d.toISOString().slice(0, 10) };
}

function inWindow(nowMs) {
  const { minutes } = bjNow(nowMs);
  return minutes >= WINDOW_START_MIN && minutes < WINDOW_END_MIN;
}

/** ISO week of the Beijing date, e.g. "2026-W49". Kaggle resets GPU quota weekly. */
function isoWeekBJ(nowMs) {
  const d = new Date(nowMs + BJ_OFFSET_MIN * 60 * 1000);
  const t = new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate()));
  const day = t.getUTCDay() || 7;
  t.setUTCDate(t.getUTCDate() + 4 - day);
  const yearStart = new Date(Date.UTC(t.getUTCFullYear(), 0, 1));
  const week = Math.ceil(((t - yearStart) / 86400000 + 1) / 7);
  return `${t.getUTCFullYear()}-W${String(week).padStart(2, "0")}`;
}

async function readState(env) {
  const raw = await env.POOL.get("state");
  if (!raw) return { holder: null, since: 0, port: null, url: null, beat: 0, machine: null };
  try {
    return JSON.parse(raw);
  } catch {
    return { holder: null, since: 0, port: null, url: null, beat: 0, machine: null };
  }
}

async function writeState(env, state) {
  await env.POOL.put("state", JSON.stringify(state));
}

async function readUsage(env, machine, nowMs) {
  const week = isoWeekBJ(nowMs);
  const raw = await env.POOL.get(`usage:${machine}`);
  if (!raw) return { week, hours: 0, beat: 0 };
  try {
    const u = JSON.parse(raw);
    if (u.week !== week) return { week, hours: 0, beat: 0 }; // quota reset on a new week
    return { week, hours: Number(u.hours) || 0, beat: Number(u.beat) || 0 };
  } catch {
    return { week, hours: 0, beat: 0 };
  }
}

/**
 * Credit GPU hours to a machine. Only `running:true` beats accrue, and the gap since the
 * previous beat is capped, so a keeper that dies for hours cannot inflate the counter.
 */
async function accrueUsage(env, machine, running, nowMs) {
  if (!machine) return null;
  const u = await readUsage(env, machine, nowMs);
  if (running) {
    const delta = u.beat ? Math.min(Math.max(nowMs - u.beat, 0), MAX_BEAT_GAP_MS) : 0;
    u.hours = Math.round((u.hours + delta / 3600000) * 10000) / 10000;
  }
  u.beat = nowMs;
  await env.POOL.put(`usage:${machine}`, JSON.stringify(u));
  return u;
}

async function usageMap(env, nowMs) {
  const out = {};
  for (const m of MACHINES) out[m] = await readUsage(env, m, nowMs);
  return out;
}

function json(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json", "cache-control": "no-store" },
  });
}

function authed(req, env) {
  const h = req.headers.get("authorization") || "";
  return h === `Bearer ${env.POOL_TOKEN}`;
}

export default {
  async fetch(req, env) {
    const url = new URL(req.url);
    const path = url.pathname.replace(/\/+$/, "") || "/";
    if (path === "/health") return json({ ok: true });
    if (!authed(req, env)) return json({ error: "unauthorized" }, 401);

    const now = Date.now();
    let state = await readState(env);

    // expire a silent holder
    if (state.holder && state.beat && now - state.beat > IDLE_RELEASE_MS) {
      state = { holder: null, since: 0, port: null, url: null, beat: 0, machine: null };
      await writeState(env, state);
    }
    // expire an over-long session
    if (state.holder && state.since && now - state.since > MAX_SESSION_MS) {
      state = { holder: null, since: 0, port: null, url: null, beat: 0, machine: null, last_reason: "max_session" };
      await writeState(env, state);
    }

    let body = {};
    if (req.method === "POST") {
      try {
        body = await req.json();
      } catch {
        body = {};
      }
    }
    const machine = body.machine || url.searchParams.get("machine") || null;
    const usage = await accrueUsage(env, machine, body.running === true, now);

    if (path === "/state") {
      return json({ state, in_window: inWindow(now), now, usage: await usageMap(env, now) });
    }

    if (path === "/claim") {
      if (!machine) return json({ ok: false, error: "machine required" }, 400);
      if (!inWindow(now)) return json({ ok: false, reason: "outside_window", state, usage });
      if (state.holder && state.holder !== machine) {
        return json({ ok: false, reason: "held_by_other", holder: state.holder, state, usage });
      }
      state = {
        holder: machine,
        since: state.holder === machine && state.since ? state.since : now,
        port: body.port ?? null,
        url: body.url ?? null,
        beat: now,
        machine,
      };
      await writeState(env, state);
      return json({ ok: true, state, usage });
    }

    if (path === "/beat") {
      if (!machine) return json({ stop: true, error: "machine required" }, 400);
      if (!inWindow(now)) return json({ stop: true, reason: "outside_window", state, usage });
      if (state.holder && state.holder !== machine) {
        return json({ stop: true, reason: "held_by_other", holder: state.holder, state, usage });
      }
      if (state.holder === machine) {
        state.beat = now;
        await writeState(env, state);
      }
      return json({ stop: false, holder: state.holder, state, usage });
    }

    if (path === "/release") {
      if (state.holder && (!machine || state.holder === machine)) {
        state = { holder: null, since: 0, port: null, url: null, beat: 0, machine: null, last_reason: body.reason || "released" };
        await writeState(env, state);
      }
      return json({ ok: true, state, usage });
    }

    return json({ error: "not found", path }, 404);
  },
};
