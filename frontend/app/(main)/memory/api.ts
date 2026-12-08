import { apiClient } from '@/lib/api';
import type {
  MemoryDetail,
  MemoryEntity,
  MemoryGraph,
  MemoryListParams,
  MemoryPage,
  MemoryStats,
} from './types';

const BASE_URL = '/api/v1/weftmem';

/** The query the server takes. `status=all` also lists facts that were replaced or retracted. */
export function toQuery(params: MemoryListParams): Record<string, string | number> {
  const query: Record<string, string | number> = {
    limit: params.limit ?? 50,
    offset: params.offset ?? 0,
  };
  if (params.type) query.type = params.type;
  if (params.speaker) query.speaker = params.speaker;
  if (params.entity) query.entity = params.entity;
  const text = params.q?.trim();
  if (text) query.q = text;
  if (params.includeInactive) query.status = 'all';
  return query;
}

/** The page shows its own message for a failure (and for "memory is off"), so no global toast. */
const QUIET = { suppressErrorToast: true } as const;

export const MemoryApi = {
  async stats(): Promise<MemoryStats> {
    const { data } = await apiClient.get<MemoryStats>(`${BASE_URL}/stats`, QUIET);
    return data;
  },

  async list(params: MemoryListParams = {}): Promise<MemoryPage> {
    const { data } = await apiClient.get<MemoryPage>(`${BASE_URL}/memories`, {
      params: toQuery(params),
      ...QUIET,
    });
    return data;
  },

  async get(memoryId: string): Promise<MemoryDetail> {
    const { data } = await apiClient.get<MemoryDetail>(
      `${BASE_URL}/memories/${encodeURIComponent(memoryId)}`,
      QUIET,
    );
    return data;
  },

  async entities(params: { q?: string; limit?: number } = {}): Promise<MemoryEntity[]> {
    const { data } = await apiClient.get<MemoryEntity[]>(`${BASE_URL}/entities`, {
      params: { limit: params.limit ?? 100, ...(params.q ? { q: params.q } : {}) },
      ...QUIET,
    });
    return data;
  },

  async graph(limit?: number): Promise<MemoryGraph> {
    const { data } = await apiClient.get<MemoryGraph>(`${BASE_URL}/graph`, {
      params: limit ? { limit } : undefined,
      ...QUIET,
    });
    return data;
  },
};
