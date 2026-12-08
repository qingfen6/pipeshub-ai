import type { MemoryGraph, MemoryGraphEdge, MemoryType } from './types';

/** What `layoutGraph` hands to React Flow (a subset of its `Node`/`Edge`). */
export interface FlowNode {
  id: string;
  position: { x: number; y: number };
  data: { label: string; type: MemoryType };
  style: Record<string, string | number>;
}

export interface FlowEdge {
  id: string;
  source: string;
  target: string;
  label?: string;
  animated?: boolean;
  style: Record<string, string | number>;
}

/** Horizontal gap between two memories that follow each other in time. */
export const COLUMN_WIDTH = 130;
/** Vertical gap between the observation lane and the fact lane. */
export const LANE_HEIGHT = 240;
/** Neighbours in one lane are staggered over this many rows, so a link between
 * two facts further apart in time does not run through the ones between. */
const STAGGER_ROWS = 3;
const STAGGER_STEP = 64;
const LABEL_CHARS = 56;

const LANE: Record<MemoryType, number> = { observation: 0, fact: 1, turn: 2 };

const NODE_COLOR: Record<MemoryType, string> = {
  observation: 'violet',
  fact: 'jade',
  turn: 'gray',
};

const EDGE_STYLE: Record<MemoryGraphEdge['link_type'], Record<string, string | number>> = {
  // An observation and a fact it rests on.
  source: { stroke: 'var(--violet-9)', strokeWidth: 1.5 },
  // Two facts that name the same entity.
  entity: { stroke: 'var(--slate-8)', strokeWidth: 1 },
  caused_by: { stroke: 'var(--amber-9)', strokeWidth: 1.5, strokeDasharray: '4 3' },
};

function clip(text: string): string {
  return text.length > LABEL_CHARS ? `${text.slice(0, LABEL_CHARS).trimEnd()}…` : text;
}

/** Smallest zoom at which a node's text is still readable. */
export const READABLE_ZOOM = 0.7;

/**
 * The newest memories that fit across `width` pixels at the readable zoom, as
 * ids. A timeline opens on its latest end: what was just remembered is what
 * a person came to check.
 */
export function newestThatFit(nodes: FlowNode[], width: number): { id: string }[] {
  const fits = Math.max(3, Math.floor(width / (COLUMN_WIDTH * READABLE_ZOOM)));
  return [...nodes]
    .sort((a, b) => a.position.x - b.position.x)
    .slice(-fits)
    .map((n) => ({ id: n.id }));
}

/**
 * Places each memory by when it happened (left to right, oldest first) and by
 * what it is (observations on the top lane, facts below). The graph is then also
 * a timeline, with no layout library to carry.
 */
export function layoutGraph(graph: MemoryGraph): { nodes: FlowNode[]; edges: FlowEdge[] } {
  const ordered = [...graph.nodes].sort((a, b) => {
    const byDate = Date.parse(a.date) - Date.parse(b.date);
    return byDate !== 0 && !Number.isNaN(byDate) ? byDate : a.id.localeCompare(b.id);
  });
  const rankInLane: Record<string, number> = {};
  const nodes: FlowNode[] = ordered.map((node, column) => {
    const inLane = rankInLane[node.type] ?? 0;
    rankInLane[node.type] = inLane + 1;
    const color = NODE_COLOR[node.type];
    return {
      id: node.id,
      position: {
        x: column * COLUMN_WIDTH,
        y: LANE[node.type] * LANE_HEIGHT + (inLane % STAGGER_ROWS) * STAGGER_STEP,
      },
      data: { label: clip(node.label), type: node.type },
      style: {
        width: 170,
        fontSize: 12,
        padding: 8,
        borderRadius: 8,
        color: 'var(--slate-12)',
        background: `var(--${color}-a3)`,
        border: `1px solid var(--${color}-8)`,
      },
    };
  });

  const known = new Set(nodes.map((n) => n.id));
  const edges: FlowEdge[] = graph.edges
    .filter((e) => known.has(e.source) && known.has(e.target))
    .map((e) => ({
      id: `${e.source}>${e.target}:${e.link_type}:${e.entity ?? ''}`,
      source: e.source,
      target: e.target,
      ...(e.link_type === 'entity' && e.entity ? { label: e.entity } : {}),
      animated: false,
      style: EDGE_STYLE[e.link_type],
    }));
  return { nodes, edges };
}
