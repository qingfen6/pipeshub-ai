'use client';

import { useCallback, useEffect, useMemo, useState } from 'react';
import { Background, Controls, ReactFlow, type Edge, type Node } from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import { Box, Flex, Text } from '@radix-ui/themes';
import { useTranslation } from 'react-i18next';
import { MemoryApi } from '../api';
import { layoutGraph, newestThatFit, READABLE_ZOOM } from '../graph-layout';
import type { MemoryGraph } from '../types';

/** The newest memories only: a hairball of hundreds helps nobody. */
const GRAPH_NODE_LIMIT = 100;

interface MemoryGraphViewProps {
  selectedId: string | null;
  onSelect: (id: string) => void;
  /** Bumped by the page's refresh button. */
  reloadKey: number;
}

function Legend() {
  const { t } = useTranslation();
  const item = (color: string, label: string, dashed = false) => (
    <Flex align="center" gap="1" key={label}>
      <span
        style={{
          width: 16,
          height: 0,
          borderTop: `2px ${dashed ? 'dashed' : 'solid'} ${color}`,
          display: 'inline-block',
        }}
      />
      <Text size="1" color="gray">
        {label}
      </Text>
    </Flex>
  );
  return (
    <Flex gap="3" wrap="wrap" px="3" pb="2">
      {item('var(--violet-9)', t('memory.graph.linkSource', { defaultValue: 'Observation rests on fact' }))}
      {item('var(--slate-8)', t('memory.graph.linkEntity', { defaultValue: 'Same entity' }))}
      {item('var(--amber-9)', t('memory.graph.linkCause', { defaultValue: 'Caused by' }), true)}
    </Flex>
  );
}

export function MemoryGraphView({ selectedId, onSelect, reloadKey }: MemoryGraphViewProps) {
  const { t } = useTranslation();
  const [graph, setGraph] = useState<MemoryGraph | null>(null);
  const [failed, setFailed] = useState(false);
  const [width, setWidth] = useState(0);
  // The canvas width, once it is on the page: how many columns open in view depends on it.
  const measure = useCallback((element: HTMLDivElement | null) => {
    if (element) setWidth(element.clientWidth);
  }, []);

  useEffect(() => {
    let cancelled = false;
    setFailed(false);
    MemoryApi.graph(GRAPH_NODE_LIMIT)
      .then((value) => {
        if (!cancelled) setGraph(value);
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      });
    return () => {
      cancelled = true;
    };
  }, [reloadKey]);

  const laid = useMemo(() => (graph ? layoutGraph(graph) : null), [graph]);
  // The picked node is drawn with a heavier border; the layout itself never changes with it.
  const nodes = useMemo<Node[]>(
    () =>
      (laid?.nodes ?? []).map((node) => ({
        ...node,
        selected: node.id === selectedId,
        style: node.id === selectedId ? { ...node.style, borderWidth: 2 } : node.style,
      })),
    [laid, selectedId],
  );
  const edges = useMemo<Edge[]>(() => laid?.edges ?? [], [laid]);

  if (failed) {
    return (
      <Text size="2" color="red" as="p" style={{ padding: 'var(--space-4)' }}>
        {t('memory.graph.loadFailed', { defaultValue: "Couldn't load the graph." })}
      </Text>
    );
  }
  if (!graph) {
    return (
      <Text size="2" color="gray" as="p" style={{ padding: 'var(--space-4)' }}>
        {t('memory.loading', { defaultValue: 'Loading…' })}
      </Text>
    );
  }
  if (graph.nodes.length === 0) {
    return (
      <Text size="2" color="gray" as="p" style={{ padding: 'var(--space-4)' }} data-testid="memory-graph-empty">
        {t('memory.graph.empty', {
          defaultValue: 'No facts or observations to draw yet. Chat with the assistant and they will appear here.',
        })}
      </Text>
    );
  }

  return (
    <Flex direction="column" style={{ flex: 1, minWidth: 0, minHeight: 0 }} data-testid="memory-graph">
      <Flex align="center" justify="between" px="3" py="2" wrap="wrap" gap="2">
        <Text size="1" color="gray">
          {graph.total_nodes > graph.nodes.length
            ? t('memory.graph.showingNewest', {
                shown: graph.nodes.length,
                total: graph.total_nodes,
                defaultValue: `Showing the newest ${graph.nodes.length} of ${graph.total_nodes}. Oldest on the left.`,
              })
            : t('memory.graph.showingAll', {
                shown: graph.nodes.length,
                defaultValue: `${graph.nodes.length} memories, oldest on the left. Observations on top, facts below.`,
              })}
        </Text>
      </Flex>
      <Legend />
      <Box ref={measure} style={{ flex: 1, minHeight: 320, borderTop: '1px solid var(--olive-3)' }}>
        {width > 0 && (
        <ReactFlow
          nodes={nodes}
          edges={edges}
          fitView
          // Opens on the newest end, at a zoom where the text can be read; the rest is a pan away.
          fitViewOptions={{
            nodes: newestThatFit(laid?.nodes ?? [], width),
            minZoom: READABLE_ZOOM,
            maxZoom: 1.2,
            padding: 0.1,
          }}
          nodesDraggable={false}
          nodesConnectable={false}
          onNodeClick={(_event, node) => onSelect(node.id)}
          proOptions={{ hideAttribution: true }}
          minZoom={0.1}
        >
          <Background />
          <Controls showInteractive={false} />
        </ReactFlow>
        )}
      </Box>
    </Flex>
  );
}
