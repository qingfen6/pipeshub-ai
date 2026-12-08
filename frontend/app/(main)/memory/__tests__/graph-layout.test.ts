import { describe, expect, it } from 'vitest';
import { COLUMN_WIDTH, LANE_HEIGHT, layoutGraph, newestThatFit, READABLE_ZOOM } from '../graph-layout';
import type { MemoryGraph } from '../types';

const graph: MemoryGraph = {
  total_nodes: 3,
  nodes: [
    { id: 'f2', type: 'fact', label: '用户养了两只乌龟', date: '2026-12-04T23:00:00Z' },
    { id: 'o1', type: 'observation', label: '用户住在杭州。', date: '2026-12-04T23:25:00Z' },
    { id: 'f1', type: 'fact', label: '用户住在杭州', date: '2026-12-04T23:10:00Z' },
  ],
  edges: [
    { source: 'o1', target: 'f1', link_type: 'source', entity: null, weight: 1 },
    { source: 'f1', target: 'f2', link_type: 'entity', entity: '用户', weight: 1 },
    { source: 'f1', target: 'gone', link_type: 'entity', entity: '用户', weight: 1 },
  ],
};

describe('layoutGraph', () => {
  it('runs oldest to newest from left to right', () => {
    const { nodes } = layoutGraph(graph);
    const x = Object.fromEntries(nodes.map((n) => [n.id, n.position.x]));
    expect(x.f2).toBe(0);
    expect(x.f1).toBe(COLUMN_WIDTH);
    expect(x.o1).toBe(2 * COLUMN_WIDTH);
  });

  it('puts observations above facts', () => {
    const { nodes } = layoutGraph(graph);
    const y = Object.fromEntries(nodes.map((n) => [n.id, n.position.y]));
    expect(y.o1).toBeLessThan(LANE_HEIGHT);
    expect(y.f1).toBeGreaterThanOrEqual(LANE_HEIGHT);
    expect(y.f2).toBeGreaterThanOrEqual(LANE_HEIGHT);
  });

  it('staggers neighbours in a lane so they do not share a row', () => {
    const { nodes } = layoutGraph(graph);
    const facts = nodes.filter((n) => n.data.type === 'fact');
    expect(new Set(facts.map((n) => n.position.y)).size).toBe(facts.length);
  });

  it('drops an edge whose end is not on the graph, and labels entity links', () => {
    const { edges } = layoutGraph(graph);
    expect(edges.map((e) => e.target)).toEqual(['f1', 'f2']);
    expect(edges.find((e) => e.target === 'f2')?.label).toBe('用户');
    expect(edges.find((e) => e.target === 'f1')).not.toHaveProperty('label');
  });

  it('gives every edge its own id and shortens a long label', () => {
    const long = { ...graph, nodes: [{ ...graph.nodes[0], label: 'x'.repeat(300) }, ...graph.nodes.slice(1)] };
    const { nodes, edges } = layoutGraph(long);
    expect(new Set(edges.map((e) => e.id)).size).toBe(edges.length);
    expect(nodes.find((n) => n.id === 'f2')?.data.label.length).toBeLessThan(80);
  });

  it('handles an empty graph', () => {
    expect(layoutGraph({ nodes: [], edges: [], total_nodes: 0 })).toEqual({ nodes: [], edges: [] });
  });
});

describe('newestThatFit', () => {
  const many: MemoryGraph = {
    total_nodes: 30,
    edges: [],
    nodes: Array.from({ length: 30 }, (_, i) => ({
      id: `n${String(i).padStart(2, '0')}`,
      type: 'fact' as const,
      label: String(i),
      date: new Date(Date.UTC(2026, 11, 1, 0, i)).toISOString(),
    })),
  };

  it('takes the newest columns that fit across the width', () => {
    const { nodes } = layoutGraph(many);
    const picked = newestThatFit(nodes, 900).map((n) => n.id);
    const fits = Math.floor(900 / (COLUMN_WIDTH * READABLE_ZOOM));
    expect(picked).toHaveLength(fits);
    expect(picked.at(-1)).toBe('n29');
    expect(picked[0]).toBe(`n${30 - fits}`);
  });

  it('shows everything when the graph is small, and never fewer than three', () => {
    const { nodes } = layoutGraph(graph);
    expect(newestThatFit(nodes, 4000)).toHaveLength(3);
    expect(newestThatFit(layoutGraph(many).nodes, 10)).toHaveLength(3);
  });
});
