import type { MemoryType } from './types';

/** Radix colour for each kind of memory, so a row's kind reads at a glance. */
export const TYPE_COLOR: Record<MemoryType, 'violet' | 'jade' | 'gray'> = {
  observation: 'violet',
  fact: 'jade',
  turn: 'gray',
};

/** English label shown when the locale has no text for `memory.type.*`. */
export const TYPE_FALLBACK_LABEL: Record<MemoryType, string> = {
  observation: 'Observation',
  fact: 'Fact',
  turn: 'Said',
};

/** A date such as "Dec 4, 2026, 3:25 PM"; an unreadable value is shown as it came. */
export function formatMemoryDate(value: string | null | undefined, locale?: string): string {
  if (!value) return '';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString(locale, { dateStyle: 'medium', timeStyle: 'short' });
}

/**
 * Whether the load failed because memory is switched off for this deployment
 * (the server answers 404 then), as opposed to a real error.
 */
export function isMemoryDisabled(error: unknown): boolean {
  const e = error as { statusCode?: number; status?: number; response?: { status?: number } } | null;
  return (e?.statusCode ?? e?.status ?? e?.response?.status) === 404;
}

/** `offset`/`limit` of the previous and next page, or null where there is none. */
export function pageBounds(
  total: number,
  offset: number,
  limit: number,
): { prev: number | null; next: number | null; from: number; to: number } {
  const from = total === 0 ? 0 : offset + 1;
  const to = Math.min(offset + limit, total);
  return {
    prev: offset > 0 ? Math.max(0, offset - limit) : null,
    next: offset + limit < total ? offset + limit : null,
    from,
    to,
  };
}
