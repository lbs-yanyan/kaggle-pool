/**
 * Kaggle pool coordinator.
 *
 * One holder at a time. Every machine asks before it keeps a GPU session:
 *   POST /claim   {machine, port, url}  -> {ok:true} if this machine may serve
 *   POST /beat    {machine}             -> {stop:bool, holder, reason}
 *   POST /release {machine}             -> clears the holder if it is this machine
 *   GET  /state                         -> current pool state
 *
 * Rules:
 *  - window 03:00-23:00 Asia/Shanghai (configurable), outside it nobody may run
 *  - a holder keeps the session for max_hours, then must release
 *  - any machine may claim when the pool is free
 */

const WINDOW_START_MIN = 3 * 60;
const WINDOW_END_MIN = 23 * 60;
const MAX_SESSION_MS = 7 * 3600 * 1000;
const IDLE_RELEASE_MS = 20 * 60 * 1000; // holder that stops beating for 20 min loses the slot

const BJ_OFFSET_MIN = 8 * 60;

function bjNow(nowMs) {
  const d = new Date(nowMs + BJ_OFFSET_MIN * 60 * 1000);
  return { minutes: d.getUTCHours() * 60 + d.getUTCMinutes(), date: d.toISOString().slice(0, 10) };
}

function inWindow(nowMs) {
  const { minutes } = bjNow(nowMs);
  return minutes >= WINDOW_START_MIN && minutes < WINDOW_END_MIN;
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

    if (path === "/state") {
      return json({ state, in_window: inWindow(now), now });
    }

    if (path === "/claim") {
      if (!machine) return json({ ok: false, error: "machine required" }, 400);
      if (!inWindow(now)) return json({ ok: false, reason: "outside_window", state });
      if (state.holder && state.holder !== machine) {
        return json({ ok: false, reason: "held_by_other", holder: state.holder, state });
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
      return json({ ok: true, state });
    }

    if (path === "/beat") {
      if (!machine) return json({ stop: true, error: "machine required" }, 400);
      if (!inWindow(now)) return json({ stop: true, reason: "outside_window", state });
      if (state.holder && state.holder !== machine) {
        return json({ stop: true, reason: "held_by_other", holder: state.holder, state });
      }
      if (state.holder === machine) {
        state.beat = now;
        await writeState(env, state);
      }
      return json({ stop: false, holder: state.holder, state });
    }

    if (path === "/release") {
      if (state.holder && (!machine || state.holder === machine)) {
        state = { holder: null, since: 0, port: null, url: null, beat: 0, machine: null, last_reason: body.reason || "released" };
        await writeState(env, state);
      }
      return json({ ok: true, state });
    }

    return json({ error: "not found", path }, 404);
  },
};
