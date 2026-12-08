import { describe, expect, it } from 'vitest';
import { toQuery } from '../api';
import { formatMemoryDate, isMemoryDisabled, pageBounds } from '../format';

describe('toQuery', () => {
  it('asks for the first page when nothing is chosen', () => {
    expect(toQuery({})).toEqual({ limit: 50, offset: 0 });
  });

  it('sends only the filters that are set', () => {
    expect(toQuery({ type: 'fact', speaker: 'user', entity: '杭州', q: '  乌龟 ', limit: 20, offset: 40 })).toEqual({
      limit: 20,
      offset: 40,
      type: 'fact',
      speaker: 'user',
      entity: '杭州',
      q: '乌龟',
    });
  });

  it('leaves a blank search out', () => {
    expect(toQuery({ q: '   ' })).not.toHaveProperty('q');
  });

  it('asks for replaced facts only when told to', () => {
    expect(toQuery({})).not.toHaveProperty('status');
    expect(toQuery({ includeInactive: true })).toMatchObject({ status: 'all' });
  });
});

describe('pageBounds', () => {
  it('has no previous page on the first one', () => {
    expect(pageBounds(120, 0, 50)).toEqual({ prev: null, next: 50, from: 1, to: 50 });
  });

  it('steps back by one page and stops at the end', () => {
    expect(pageBounds(120, 100, 50)).toEqual({ prev: 50, next: null, from: 101, to: 120 });
  });

  it('never goes below zero', () => {
    expect(pageBounds(120, 20, 50).prev).toBe(0);
  });

  it('shows 0 of 0 for an empty list', () => {
    expect(pageBounds(0, 0, 50)).toEqual({ prev: null, next: null, from: 0, to: 0 });
  });
});

describe('isMemoryDisabled', () => {
  it('is true for a 404 however the status is carried', () => {
    expect(isMemoryDisabled({ statusCode: 404 })).toBe(true);
    expect(isMemoryDisabled({ response: { status: 404 } })).toBe(true);
  });

  it('is false for other failures', () => {
    expect(isMemoryDisabled({ statusCode: 500 })).toBe(false);
    expect(isMemoryDisabled(new Error('x'))).toBe(false);
    expect(isMemoryDisabled(null)).toBe(false);
  });
});

describe('formatMemoryDate', () => {
  it('is empty for no date and leaves an unreadable one as it came', () => {
    expect(formatMemoryDate(null)).toBe('');
    expect(formatMemoryDate('not a date')).toBe('not a date');
  });

  it('formats a real date', () => {
    expect(formatMemoryDate('2026-12-04T15:25:32Z', 'en-US')).toMatch(/2026/);
  });
});
