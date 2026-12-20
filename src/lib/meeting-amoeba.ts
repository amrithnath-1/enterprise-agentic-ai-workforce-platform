/**
 * Meeting amoeba - the pure model.
 *
 * Turns a real meeting (tasks + messages, as the API returns them) into what the amoeba shows:
 *   - one nucleus per participant (you, the coordinator, one per AI role),
 *   - a state for each nucleus taken from the REAL task statuses,
 *   - strands for "uses results from" links,
 *   - and, by comparing two successive snapshots, the events that actually happened in between
 *     (a delegation, a hand-off, an agent speaking, a task finishing or failing).
 *
 * Nothing here invents activity: no message and no status change in the data means no movement beyond a calm idle breath.
 * No DOM and no React, so the same code runs in the app and in tests.
 */

export type NodeKind = "you" | "coordinator" | "agent";
export type NodeState = "idle" | "waiting" | "working" | "approval" | "done" | "failed" | "skipped";

export interface AmoebaTask {
  id: string; key: string; role_key: string; role_name: string; title: string; depends_on: string[]; status: string;
}
export interface AmoebaMessage {
  id: string; seq: number; sender_kind: "user" | "coordinator" | "agent" | "system" | string;
  sender_name: string; recipient_name: string; kind: string; task_id: string | null; content: string;
}
export interface AmoebaMeeting {
  id: string; status: string; tasks: AmoebaTask[]; messages: AmoebaMessage[];
}

export interface AmoebaNodeSpec {
  id: string;                 // "you" | "coordinator" | the role key
  kind: NodeKind;
  label: string;
  state: NodeState;
  /** Position on the unit ellipse: x and y in [-1, 1] (the engine scales it to pixels). */
  x: number; y: number;
}
export interface AmoebaEdgeSpec { from: string; to: string; state: "idle" | "active" | "done" }

export const YOU = "you";
export const COORDINATOR = "coordinator";

const LIVE = new Set(["planning", "queued", "running"]);

/** One state for a role that may own several tasks: the most urgent thing about it wins. */
export function roleState(tasks: AmoebaTask[]): NodeState {
  const s = tasks.map((t) => t.status);
  if (s.includes("running")) return "working";
  if (s.includes("awaiting_approval") || s.includes("waiting_setup")) return "approval";
  if (s.includes("failed")) return "failed";
  if (s.some((x) => x === "pending" || x === "queued")) return "waiting";
  if (s.length > 0 && s.every((x) => x === "completed")) return "done";
  if (s.length > 0 && s.every((x) => x === "skipped" || x === "cancelled")) return "skipped";
  if (s.includes("completed")) return "done";
  return "idle";
}

function coordinatorState(m: AmoebaMeeting): NodeState {
  if (LIVE.has(m.status)) return "working";
  if (m.status === "awaiting_approval" || m.status === "waiting_setup") return "approval";
  if (m.status === "failed") return "failed";
  if (m.status === "completed" || m.status === "partial") return "done";
  return "idle";
}

const COMPACT: Record<string, string> = {
  DIGITAL_MARKETING_MANAGER: "Marketing", DATA_INTELLIGENCE_ANALYST: "Data", INSTITUTIONAL_CLERK: "Clerk",
  MEDICAL_ASSISTANT: "Clinic", PROJECT_MANAGER: "Projects", SALES_DEVELOPMENT_REP: "Sales", FINANCIAL_ANALYST: "Finance",
  HR_BUSINESS_PARTNER: "People", CUSTOMER_SUCCESS_MANAGER: "Customers", OPERATIONS_ANALYST: "Operations",
  COMPLIANCE_REVIEWER: "Compliance",
};

/** One short word for the node label (the full name stays in the task list): "Marketing", "Finance", "Compliance". */
export function compactLabel(roleKey: string, roleName: string): string {
  return COMPACT[roleKey] ?? shortName((roleName || roleKey).replace(/\b(AI|Agent|Manager|Analyst|Assistant)\b/g, "").trim() || roleName || roleKey, 14);
}

/** Short on-screen name: "Digital Marketing Manager" stays, a very long one is trimmed. */
export function shortName(name: string, max = 26): string {
  const n = (name || "").trim();
  return n.length <= max ? n : `${n.slice(0, max - 1).trimEnd()}…`;
}

/** Roles in the order their first task appears. */
export function roleOrder(tasks: AmoebaTask[]): string[] {
  const out: string[] = [];
  for (const t of tasks) if (!out.includes(t.role_key)) out.push(t.role_key);
  return out;
}

/**
 * Layout on a unit ellipse: the person on the left, the coordinator in the middle, the AI roles spread around the
 * rest of the ring, clockwise from the upper left. Stable: the same meeting always gives the same places.
 */
export function buildNodes(m: AmoebaMeeting): AmoebaNodeSpec[] {
  const roles = roleOrder(m.tasks);
  const nodes: AmoebaNodeSpec[] = [
    { id: YOU, kind: "you", label: "You", state: "idle", x: -1, y: 0 },
    { id: COORDINATOR, kind: "coordinator", label: "Coordinator", state: coordinatorState(m), x: 0, y: 0 },
  ];
  const n = roles.length;
  roles.forEach((rk, i) => {
    // Angles are measured from "up", clockwise. The roles fan out around the right side, leaving the left to "You":
    // at most 75° apart, so few roles stay together and many fill an arc that ends 45° short of "You" on both sides.
    // Many roles: the arc widens a little and alternate roles sit on an inner ring, so labels never collide.
    const span = n > 6 ? 300 : 270;
    const step = n > 1 ? Math.min(75, span / (n - 1)) : 0;
    const deg = 90 + (i - (n - 1) / 2) * step;
    const a = ((deg - 90) * Math.PI) / 180;
    const ring = n > 6 && i % 2 === 1 ? 0.8 : 1;
    const ts = m.tasks.filter((t) => t.role_key === rk);
    nodes.push({
      id: rk, kind: "agent", label: compactLabel(rk, ts[0]?.role_name ?? rk), state: roleState(ts),
      x: Math.cos(a) * ring, y: Math.sin(a) * ring,
    });
  });
  return nodes;
}

/** "Uses results from" links between roles (not between a role and itself), with how far along each one is. */
export function buildEdges(m: AmoebaMeeting): AmoebaEdgeSpec[] {
  const byKey = new Map(m.tasks.map((t) => [t.key, t]));
  const seen = new Set<string>();
  const out: AmoebaEdgeSpec[] = [];
  for (const t of m.tasks) {
    for (const d of t.depends_on) {
      const up = byKey.get(d);
      if (!up || up.role_key === t.role_key) continue;
      const id = `${up.role_key}>${t.role_key}`;
      const existing = out.find((e) => `${e.from}>${e.to}` === id);
      // flow shows only while the receiver is working on the result, or has everything it needs and is next
      const ready = t.depends_on.every((k) => byKey.get(k)?.status === "completed");
      const state: AmoebaEdgeSpec["state"] =
        t.status === "completed" ? "done"
        : up.status === "completed" && (t.status === "running" || (ready && (t.status === "pending" || t.status === "queued"))) ? "active"
        : "idle";
      if (existing) { if (state === "active" || (state === "done" && existing.state === "idle")) existing.state = state; continue; }
      if (!seen.has(id)) { seen.add(id); out.push({ from: up.role_key, to: t.role_key, state }); }
    }
  }
  return out;
}

// ── events: what happened between two snapshots ────────────────────────────────────────────────────

export type AmoebaEvent =
  | { type: "packet"; from: string; to: string; kind: "delegation" | "handoff" | "user" }
  | { type: "speak"; node: string; text: string }
  | { type: "wake" | "settle" | "alarm" | "ripple"; node: string };

/** Plain, short text for a bubble: markdown marks stripped, first sentence, trimmed to `max` characters. */
export function snippet(text: string, max = 56): string {
  const flat = (text || "")
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/[`*_#>|]/g, "")
    .replace(/\[(.*?)\]\(.*?\)/g, "$1")
    .replace(/\s+/g, " ")
    .trim();
  if (!flat) return "";
  const first = flat.split(/(?<=[.!?])\s/)[0] ?? flat;
  return first.length <= max ? first : `${first.slice(0, max - 1).trimEnd()}…`;
}

function roleOfMessage(m: AmoebaMessage, next: AmoebaMeeting): string | null {
  if (m.task_id) {
    const t = next.tasks.find((x) => x.id === m.task_id);
    if (t) return t.role_key;
  }
  const byName = next.tasks.find((t) => t.role_name === m.sender_name || t.role_name === m.recipient_name);
  return byName ? byName.role_key : null;
}

/**
 * The events between `prev` and `next`. With no `prev` (the first time a meeting is shown) there are none: opening
 * a finished meeting must not replay its whole history.
 */
export function diffMeeting(prev: AmoebaMeeting | null, next: AmoebaMeeting): AmoebaEvent[] {
  if (!prev || prev.id !== next.id) return [];
  const events: AmoebaEvent[] = [];
  const known = new Set(prev.messages.map((m) => m.id));
  const fresh = next.messages.filter((m) => !known.has(m.id)).sort((a, b) => a.seq - b.seq);

  for (const m of fresh) {
    if (m.sender_kind === "user") {
      events.push({ type: "packet", from: YOU, to: COORDINATOR, kind: "user" });
      events.push({ type: "speak", node: YOU, text: snippet(m.content) });
    } else if (m.kind === "delegation") {
      const to = roleOfMessage(m, next);
      if (to) events.push({ type: "packet", from: COORDINATOR, to, kind: "delegation" });
    } else if (m.sender_kind === "agent") {
      const from = roleOfMessage(m, next);
      if (!from) continue;
      events.push({ type: "speak", node: from, text: snippet(m.content) });
      // hand the result on to every role that uses it
      const mine = next.tasks.filter((t) => t.role_key === from).map((t) => t.key);
      const to = new Set<string>();
      for (const t of next.tasks) if (t.role_key !== from && t.depends_on.some((d) => mine.includes(d))) to.add(t.role_key);
      for (const r of to) events.push({ type: "packet", from, to: r, kind: "handoff" });
    } else if (m.sender_kind === "coordinator") {
      events.push({ type: "speak", node: COORDINATOR, text: snippet(m.content) });
    } else {
      events.push({ type: "ripple", node: COORDINATOR });
    }
  }

  const before = new Map(prev.tasks.map((t) => [t.id, t.status]));
  for (const t of next.tasks) {
    const was = before.get(t.id);
    if (was === undefined || was === t.status) continue;
    if (t.status === "running") events.push({ type: "wake", node: t.role_key });
    else if (t.status === "completed") events.push({ type: "settle", node: t.role_key });
    else if (t.status === "failed") events.push({ type: "alarm", node: t.role_key });
  }
  if (prev.status !== next.status && (next.status === "completed" || next.status === "partial")) {
    events.push({ type: "settle", node: COORDINATOR });
  }
  return events;
}

/** One calm sentence for the caption under the amoeba and for screen readers. */
export function describe(nodes: AmoebaNodeSpec[], status: string): string {
  const agents = nodes.filter((n) => n.kind === "agent");
  const working = agents.filter((n) => n.state === "working").map((n) => n.label);
  const approval = agents.filter((n) => n.state === "approval").map((n) => n.label);
  const failed = agents.filter((n) => n.state === "failed").map((n) => n.label);
  const list = (xs: string[]) => (xs.length <= 2 ? xs.join(" and ") : `${xs.slice(0, 2).join(", ")} and ${xs.length - 2} more`);
  if (approval.length) return `${list(approval)} is waiting for a person to approve or set something up.`;
  if (working.length) return `${list(working)} ${working.length === 1 ? "is" : "are"} working now.`;
  if (status === "planning") return "The coordinator is planning who does what.";
  if (status === "queued") return "The team is about to start.";
  if (status === "cancelled") return "This meeting was cancelled.";
  if (failed.length) return `${list(failed)} could not finish. The rest of the team continued where it could.`;
  if (status === "completed") return "All tasks are done.";
  if (status === "partial") return "Finished, with some tasks not completed.";
  if (status === "failed") return "The meeting could not finish.";
  return agents.length ? "Waiting for the next step." : "No tasks yet.";
}
