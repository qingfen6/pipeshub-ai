/**
 * What `GET /api/v1/weftmem/*` returns. The shapes mirror
 * `backend/python/app/modules/weftmem/browse.py`.
 */

export const MEMORY_TYPES = ['observation', 'fact', 'turn'] as const;
export type MemoryType = (typeof MEMORY_TYPES)[number];

export interface MemoryItem {
  id: string;
  type: MemoryType;
  text: string;
  speaker: string | null;
  date: string;
  status: string | null;
  entities: string[];
  /** Observations: how many facts it was consolidated from. */
  proof_count: number | null;
  suspicious: boolean;
  conversation_id: string | null;
}

export interface MemoryPage {
  items: MemoryItem[];
  total: number;
  limit: number;
  offset: number;
}

export interface MemoryDetail {
  item: MemoryItem;
  /** What this was read from: a fact's turns, an observation's facts. */
  sources: MemoryItem[];
  /** What was read out of this: a turn's facts, a fact's observations. */
  derived: MemoryItem[];
  /** Other versions of the same fact, oldest first. */
  history: MemoryItem[];
}

export interface MemoryStats {
  turns: number;
  facts: number;
  observations: number;
  inactive: number;
  entities: number;
  speakers: Record<string, number>;
  first_date: string | null;
  last_date: string | null;
}

export interface MemoryEntity {
  name: string;
  mention_count: number;
  first_seen: string | null;
  last_seen: string | null;
}

export interface MemoryGraphNode {
  id: string;
  type: MemoryType;
  label: string;
  date: string;
}

export interface MemoryGraphEdge {
  source: string;
  target: string;
  link_type: 'entity' | 'source' | 'caused_by';
  entity: string | null;
  weight: number;
}

export interface MemoryGraph {
  nodes: MemoryGraphNode[];
  edges: MemoryGraphEdge[];
  total_nodes: number;
}

export interface MemoryListParams {
  type?: MemoryType;
  speaker?: string;
  entity?: string;
  q?: string;
  includeInactive?: boolean;
  limit?: number;
  offset?: number;
}
