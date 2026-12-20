/**
 * MeetingAmoeba - the Meeting Room's organism, in the same look as the rest of EAAWP (AgentOrganism / AmoebaButton):
 * layered membranes, a nucleus, nodes on curved spokes, one particle at a time running along a spoke.
 *
 * What is different is that every particle means something, and all of it comes from the real meeting:
 *   - outward from the nucleus (the Coordinator) to a role  = the Coordinator handed that role a task,
 *   - inward from a role to the nucleus                     = that role reported a result,
 *   - along a dashed arc from one role to another           = a result handed on to the role that uses it,
 *   - from "You" to the nucleus                              = you sent the team a message.
 * A role that is working has a pulsing node and a small stream of particles on its spoke. A role that waits for a
 * person gets a slowly turning dashed ring. A finished role is filled in. No data, no movement beyond the quiet breath.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { blobPath } from "./blob";
import { cn } from "@/lib/utils";
import {
  buildEdges, buildNodes, COORDINATOR, describe, diffMeeting, YOU,
  type AmoebaEvent, type AmoebaMeeting, type AmoebaNodeSpec, type NodeState,
} from "@/lib/meeting-amoeba";

const W = 640, H = 380, CX = W / 2, CY = H / 2, RX = 250, RY = 148, BASE_R = 78;
const EVENT_GAP = 0.55, PACKET_S = 1.3, BUBBLE_S = 4.5, FLASH_S = 1.6, MAX_QUEUE = 24;

const ENERGY: Record<string, number> = {
  planning: 0.85, queued: 0.45, running: 1, awaiting_approval: 0.35, waiting_setup: 0.35,
  completed: 0.25, partial: 0.3, failed: 1.1, cancelled: 0.2,
};
const STATE_WORD: Record<NodeState, string> = {
  idle: "", waiting: "waiting", working: "working", approval: "needs approval", done: "done", failed: "failed", skipped: "skipped",
};

type Packet = { from: string; to: string; t0: number; kind: "delegation" | "handoff" | "user" | "result" };
type Bubble = { node: string; text: string; t0: number };
type Flash = { node: string; t0: number; kind: "settle" | "alarm" | "wake" | "ripple" };
type Queued = { at: number; ev: AmoebaEvent };

/** One tiny shiny particle: a soft glow under a small bright core. */
function Spark({ x, y, r = 1.5, o = 1 }: { x: number; y: number; r?: number; o?: number }) {
  return (
    <g opacity={o}>
      <circle cx={x} cy={y} r={r * 3} fill="var(--color-foreground)" opacity={0.5} filter="url(#mt-glow)" />
      <circle cx={x} cy={y} r={r} fill="var(--color-foreground)" />
    </g>
  );
}

const clock = () => (typeof performance === "undefined" ? 0 : performance.now() / 1000);
const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));
const quad = (a: number, c: number, b: number, u: number) => (1 - u) * (1 - u) * a + 2 * (1 - u) * u * c + u * u * b;

export function MeetingAmoeba({ meeting, className }: { meeting: AmoebaMeeting; className?: string }) {
  const nodes = useMemo(() => buildNodes(meeting), [meeting]);
  const edges = useMemo(() => buildEdges(meeting), [meeting]);
  const caption = describe(nodes, meeting.status);
  const reduced = useMemo(() => typeof window !== "undefined" && (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false), []);

  const [now, setNow] = useState(clock);
  const sim = useRef({ queue: [] as Queued[], packets: [] as Packet[], bubbles: [] as Bubble[], flashes: [] as Flash[], nextSlot: 0 });
  const prev = useRef<AmoebaMeeting | null>(null);
  const known = useRef(new Set<string>());
  known.current = new Set(nodes.map((n) => n.id));
  const t0 = useRef(clock());

  // on a phone the drawing is scaled down to about half size; grow the type so the labels stay readable
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(640);
  useEffect(() => {
    const el = box.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(([e]) => e && setWidth(e.contentRect.width || 640));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const agentCount = nodes.filter((n) => n.kind === "agent").length;
  const k = clamp(600 / width, 1, 1.6) * (agentCount > 8 ? 0.9 : 1);
  // a role that joins mid-meeting grows in; the ones already on screen when it opened do not
  const born = useRef(new Map<string, number>());
  const seeded = useRef(false);

  // new snapshot: queue what really happened since the last one, spaced out so it never turns into a flurry
  useEffect(() => {
    const events = reduced ? [] : diffMeeting(prev.current, meeting);
    prev.current = meeting;
    if (!events.length) return;
    const s = sim.current, base = Math.max(clock(), s.nextSlot);
    events.forEach((ev, i) => s.queue.push({ at: base + i * EVENT_GAP, ev }));
    s.nextSlot = base + events.length * EVENT_GAP;
    if (s.queue.length > MAX_QUEUE) s.queue.splice(0, s.queue.length - MAX_QUEUE);
  }, [meeting, reduced]);

  useEffect(() => {
    if (reduced) return;
    let raf = 0;
    const loop = (ts: number) => {
      const t = ts / 1000, s = sim.current, has = (id: string) => known.current.has(id);
      while (s.queue.length && s.queue[0]!.at <= t) {
        const ev = s.queue.shift()!.ev;
        if (ev.type === "packet") { if (has(ev.from) && has(ev.to)) s.packets.push({ from: ev.from, to: ev.to, t0: t, kind: ev.kind }); }
        else if (ev.type === "speak") {
          if (!has(ev.node)) continue;
          s.flashes.push({ node: ev.node, t0: t, kind: "ripple" });
          // a role reporting back sends its result inward to the nucleus (a hand-off packet is queued separately)
          if (ev.node !== COORDINATOR && ev.node !== YOU) s.packets.push({ from: ev.node, to: COORDINATOR, t0: t, kind: "result" });
          if (ev.text) {
            s.bubbles = s.bubbles.filter((b) => b.node !== ev.node);
            s.bubbles.push({ node: ev.node, text: ev.text, t0: t });
            if (s.bubbles.length > 2) s.bubbles.shift();
          }
        } else if (has(ev.node)) s.flashes.push({ node: ev.node, t0: t, kind: ev.type });
      }
      s.packets = s.packets.filter((p) => t - p.t0 < PACKET_S);
      s.bubbles = s.bubbles.filter((b) => t - b.t0 < BUBBLE_S);
      s.flashes = s.flashes.filter((f) => t - f.t0 < FLASH_S);
      setNow(t);
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [reduced]);

  const t = reduced ? 0 : now - t0.current;     // animation time for the wobble
  const abs = reduced ? 0 : now;                // clock time, the one events are scheduled on
  const energy = ENERGY[meeting.status] ?? 0.4;
  const waiting = nodes.some((n) => n.state === "approval");

  const place = (n: AmoebaNodeSpec) => ({ x: CX + n.x * RX, y: CY + n.y * RY });
  const at = new Map(nodes.map((n, i) => [n.id, { ...place(n), i }]));
  // the same wobbling control point is used to draw a spoke and to place a particle on it, so particles ride the line
  const ctrl = (id: string) => {
    const p = at.get(id)!;
    return { x: (CX + p.x) / 2 + Math.sin(t + p.i) * 14, y: (CY + p.y) / 2 + Math.cos(t + p.i) * 14 };
  };
  const onSpoke = (id: string, u: number) => {         // u: 0 at the nucleus, 1 at the node
    const p = at.get(id)!, c = ctrl(id);
    return { x: quad(CX, c.x, p.x, u), y: quad(CY, c.y, p.y, u) };
  };
  const arc = (a: string, b: string) => {              // dashed arc between two roles, bowed toward the nucleus
    const pa = at.get(a)!, pb = at.get(b)!;
    const mx = (pa.x + pb.x) / 2, my = (pa.y + pb.y) / 2;
    return { pa, pb, cx: mx + (CX - mx) * 0.45, cy: my + (CY - my) * 0.45 };
  };
  const onArc = (a: string, b: string, u: number) => {
    const g = arc(a, b);
    return { x: quad(g.pa.x, g.cx, g.pb.x, u), y: quad(g.pa.y, g.cy, g.pb.y, u) };
  };
  const spokeId = (p: Packet) => (p.from === COORDINATOR ? p.to : p.to === COORDINATOR ? p.from : p.from === YOU ? YOU : null);

  const s = sim.current;
  for (const n of nodes) if (!born.current.has(n.id)) born.current.set(n.id, !seeded.current || reduced ? -99 : abs);
  seeded.current = true;
  const active = nodes.filter((n) => n.kind === "agent" && n.state === "working").map((n) => n.id);

  return (
    <div ref={box} className={cn("grid-canvas relative border border-border", className)}>
      <svg viewBox={`0 0 ${W} ${H}`} className="block h-[300px] w-full select-none sm:h-[340px]" role="img"
        aria-label={`Meeting overview. ${caption}`}>
        <defs>
          <radialGradient id="mt-core" cx="42%" cy="38%">
            <stop offset="0%" stopColor="var(--color-foreground)" stopOpacity="0.22" />
            <stop offset="55%" stopColor="var(--color-foreground)" stopOpacity="0.07" />
            <stop offset="100%" stopColor="var(--color-foreground)" stopOpacity="0.02" />
          </radialGradient>
          <filter id="mt-blur"><feGaussianBlur stdDeviation="9" /></filter>
          <filter id="mt-glow" x="-200%" y="-200%" width="500%" height="500%"><feGaussianBlur stdDeviation="1.6" /></filter>
        </defs>

        {/* membranes: the same three layers as the AI environment; they tighten while something waits for a person */}
        <path d={blobPath(CX, CY, BASE_R * 1.55 * (waiting ? 0.93 : 1), t * 0.5, energy * 0.6)} fill="none"
          stroke="var(--color-border-strong)" strokeDasharray="2 6" strokeWidth="1" opacity={0.7} />
        <path d={blobPath(CX, CY, BASE_R * 1.22 * (waiting ? 0.95 : 1), t * 0.75 + 1.5, energy * 0.8)} fill="none"
          stroke="var(--color-foreground)" strokeWidth="1" opacity={0.28 + energy * 0.25} />
        <path d={blobPath(CX, CY, BASE_R, t, energy)} fill="url(#mt-core)" filter="url(#mt-blur)" />
        <path d={blobPath(CX, CY, BASE_R, t, energy)} fill="none" stroke="var(--color-foreground)" strokeWidth="1.5" />

        {/* nucleus = the Coordinator */}
        <circle cx={CX} cy={CY} r={5 + Math.sin(t * 2.2) * (1 + energy)} fill="var(--color-foreground)" />
        <text x={CX} y={CY + 26 + (k - 1) * 8} textAnchor="middle" className="fill-muted-foreground"
          style={{ fontSize: 9 * k, letterSpacing: "0.18em", fontFamily: "var(--font-mono)" }}>
          {meeting.status.replace(/_/g, " ").toUpperCase()}
        </text>

        {/* hand-offs between roles: dashed arcs; particles run only while the receiving role is about to use or is using the result */}
        {edges.map((e, i) => {
          if (!at.has(e.from) || !at.has(e.to)) return null;
          const g = arc(e.from, e.to);
          const mid = onArc(e.from, e.to, 0.56), ahead = onArc(e.from, e.to, 0.6), ang = Math.atan2(ahead.y - mid.y, ahead.x - mid.x) * 180 / Math.PI;
          return (
            <g key={`${e.from}>${e.to}`} opacity={e.state === "idle" ? 0.28 : 0.85}>
              <path d={`M ${g.pa.x} ${g.pa.y} Q ${g.cx} ${g.cy} ${g.pb.x} ${g.pb.y}`} fill="none" stroke="var(--color-foreground)"
                strokeWidth={e.state === "done" ? 1 : 1.2} strokeDasharray={e.state === "done" ? undefined : "3 4"} />
              <polygon points="0,-3 6,0 0,3" transform={`translate(${mid.x} ${mid.y}) rotate(${ang})`} fill="var(--color-foreground)" />
              {e.state === "active" && !reduced && [0, 1, 2, 3].map((k) => {
                const u = (t * 0.3 + k / 4 + i * 0.13) % 1, p = onArc(e.from, e.to, u);
                return <Spark key={k} x={p.x} y={p.y} r={1.3} />;
              })}
            </g>
          );
        })}

        {/* spokes from the nucleus to every participant, with a stream of particles on the spoke of a working role */}
        {nodes.map((n) => {
          const p = at.get(n.id)!, c = ctrl(n.id), busy = n.state === "working";
          return (
            <g key={`s-${n.id}`}>
              <path d={`M ${CX} ${CY} Q ${c.x} ${c.y} ${p.x} ${p.y}`} fill="none"
                stroke={busy ? "var(--color-foreground)" : "var(--color-border-strong)"} strokeWidth={busy ? 1.4 : 1}
                opacity={busy ? 0.9 : n.state === "idle" || n.state === "waiting" || n.state === "skipped" ? 0.28 : 0.45} />
              {busy && !reduced && [0, 1].map((k) => {
                const q = onSpoke(n.id, (t * 0.4 + k * 0.5) % 1);
                return <Spark key={k} x={q.x} y={q.y} r={1.1} o={0.85} />;
              })}
            </g>
          );
        })}

        {/* nodes */}
        {nodes.filter((n) => n.kind !== "coordinator").map((n) => {
          const p = at.get(n.id)!, st = n.state;
          const flash = s.flashes.find((f) => f.node === n.id), age = flash ? clamp((abs - flash.t0) / FLASH_S, 0, 1) : 1;
          const grow = clamp((abs - (born.current.get(n.id) ?? -99)) / 0.7, 0, 1), g = grow * grow * (3 - 2 * grow);
          const base = (n.kind === "you" ? 4 : 5) * g;
          const r = st === "working" ? 7 + Math.sin(t * 5) * 1.2 : flash?.kind === "wake" && age < 1 ? 7 + (1 - age) * 3 : base;
          const failed = st === "failed", done = st === "done";
          const quiet = st === "idle" || st === "waiting" || st === "skipped";
          return (
            <g key={n.id} opacity={g}>
              {grow < 1 && <circle cx={p.x} cy={p.y} r={6 + grow * 26} fill="none" stroke="var(--color-foreground)" strokeWidth="1" opacity={0.7 * (1 - grow)} />}
              {st === "approval" && (
                <circle cx={p.x} cy={p.y} r={r + 6} fill="none" stroke="var(--color-foreground)" strokeWidth="1.2" strokeDasharray="3 4"
                  transform={`rotate(${t * 20} ${p.x} ${p.y})`} />
              )}
              {flash && age < 1 && (flash.kind === "ripple" || flash.kind === "settle") && (
                <circle cx={p.x} cy={p.y} r={r + 4 + age * 22} fill="none" stroke="var(--color-foreground)" strokeWidth="1.2" opacity={0.6 * (1 - age)} />
              )}
              {flash && age < 1 && flash.kind === "alarm" && (
                <circle cx={p.x} cy={p.y} r={r + 4 + age * 14} fill="none" stroke="var(--color-destructive)" strokeWidth="1.4" opacity={0.8 * (1 - age)} />
              )}
              <circle cx={p.x} cy={p.y} r={r}
                fill={done ? "var(--color-foreground)" : "var(--color-surface)"}
                stroke={failed ? "var(--color-destructive)" : quiet ? "var(--color-border-strong)" : "var(--color-foreground)"}
                strokeWidth="1.5" strokeDasharray={st === "waiting" ? "2 2" : undefined} />
              {failed && <path d={`M ${p.x - 2.5} ${p.y - 2.5} L ${p.x + 2.5} ${p.y + 2.5} M ${p.x + 2.5} ${p.y - 2.5} L ${p.x - 2.5} ${p.y + 2.5}`} stroke="var(--color-destructive)" strokeWidth="1.4" />}
              <text x={p.x} y={p.y - 13 - (k - 1) * 4} textAnchor="middle" className={quiet ? "fill-muted-foreground" : "fill-foreground"}
                style={{ fontSize: 9.5 * k, letterSpacing: "0.12em", fontFamily: "var(--font-mono)", textTransform: "uppercase" }}>
                {n.label}
              </text>
              {STATE_WORD[st] && (
                <text x={p.x} y={p.y + 19 + (k - 1) * 8} textAnchor="middle" className="fill-muted-foreground"
                  style={{ fontSize: 8 * k, letterSpacing: "0.14em", fontFamily: "var(--font-mono)", textTransform: "uppercase" }}>
                  {STATE_WORD[st]}
                </text>
              )}
            </g>
          );
        })}

        {/* travelling particles: each one is a real message, result or hand-off */}
        {s.packets.map((pk, i) => {
          const u = clamp((abs - pk.t0) / PACKET_S, 0, 1), e = u * u * (3 - 2 * u);
          const pos = (uu: number) => {
            if (pk.kind === "handoff") return onArc(pk.from, pk.to, uu);
            const id = spokeId(pk); if (!id || !at.has(id)) return { x: CX, y: CY };
            return onSpoke(id, pk.from === COORDINATOR ? uu : 1 - uu);       // outward = handed a task; inward = reporting back
          };
          const head = pos(e);
          return (
            <g key={`${pk.from}>${pk.to}@${pk.t0}-${i}`}>
              {[1, 2, 3, 4].map((k) => { const q = pos(Math.max(0, e - k * 0.035)); return <circle key={k} cx={q.x} cy={q.y} r={1.7 - k * 0.3} fill="var(--color-foreground)" opacity={0.55 - k * 0.12} />; })}
              <Spark x={head.x} y={head.y} r={1.9} />
            </g>
          );
        })}

        {/* what was just said, in a few words, next to whoever said it */}
        {s.bubbles.map((b) => {
          const p = at.get(b.node); if (!p) return null;
          const age = abs - b.t0, a = clamp(Math.min(age / 0.3, (BUBBLE_S - age) / 0.8), 0, 1);
          const text = b.text.length > 40 ? `${b.text.slice(0, 39)}…` : b.text;
          const w = (text.length * 5.6 + 14) * k, x = clamp(p.x - w / 2, 6, W - w - 6), y = clamp(p.y - 44 * k, 4, H - 30 * k);
          return (
            <g key={b.node} opacity={a}>
              <rect x={x} y={y} width={w} height={18 * k} fill="var(--color-surface)" stroke="var(--color-border-strong)" strokeWidth="1" />
              <text x={x + 7 * k} y={y + 12.5 * k} className="fill-foreground" style={{ fontSize: 9.5 * k, fontFamily: "var(--font-mono)" }}>{text}</text>
            </g>
          );
        })}
      </svg>
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 border-t border-border px-3 py-1.5">
        <p aria-live="polite" className="text-[12px] text-muted-foreground">{caption}</p>
        <p className="font-mono text-[9px] tracking-[0.1em] text-muted-foreground">
          PARTICLE = A REAL TASK, RESULT OR HAND-OFF{active.length ? ` · ${active.length} WORKING` : ""}
        </p>
      </div>
    </div>
  );
}
