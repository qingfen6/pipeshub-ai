'use client';

import type React from 'react';
import { useCallback, useEffect, useState } from 'react';
import {
  Box,
  Button,
  Callout,
  Flex,
  IconButton,
  SegmentedControl,
  Select,
  Switch,
  Text,
  TextField,
} from '@radix-ui/themes';
import { useTranslation } from 'react-i18next';
import { MaterialIcon } from '@/app/components/ui/MaterialIcon';
import { SidebarExpandButton } from '@/app/components/sidebar/sidebar-expand-button';
import { MOBILE_HAMBURGER_GUTTER_PX } from '@/app/components/sidebar';
import { useIsMobile } from '@/lib/hooks/use-is-mobile';
import { MemoryApi } from './api';
import { isMemoryDisabled, pageBounds } from './format';
import type { MemoryPage, MemoryStats, MemoryType } from './types';
import { MemoryDetail } from './components/memory-detail';
import { MemoryGraphView } from './components/memory-graph';
import { MemoryRow } from './components/memory-row';
import { StatCards } from './components/stat-cards';

const PAGE_SIZE = 50;
const SEARCH_DEBOUNCE_MS = 300;
const ANY_SPEAKER = '__any__';

type LoadState = 'loading' | 'ready' | 'disabled' | 'failed';
type View = 'list' | 'graph';

const HEADER_STYLE: React.CSSProperties = {
  height: 40,
  borderBottom: '1px solid var(--olive-3)',
  flexShrink: 0,
};

export default function MemoryPage() {
  const { t } = useTranslation();
  const isMobile = useIsMobile();

  const [stats, setStats] = useState<MemoryStats | null>(null);
  const [page, setPage] = useState<MemoryPage | null>(null);
  const [state, setState] = useState<LoadState>('loading');
  const [type, setType] = useState<MemoryType | undefined>(undefined);
  const [speaker, setSpeaker] = useState<string | undefined>(undefined);
  const [text, setText] = useState('');
  const [query, setQuery] = useState('');
  const [includeInactive, setIncludeInactive] = useState(false);
  const [offset, setOffset] = useState(0);
  const [selected, setSelected] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);
  const [view, setView] = useState<View>('list');

  // The search box feeds the query after a pause, so typing does not call the server per key.
  useEffect(() => {
    const timer = setTimeout(() => {
      setQuery(text);
      setOffset(0);
    }, SEARCH_DEBOUNCE_MS);
    return () => clearTimeout(timer);
  }, [text]);

  useEffect(() => {
    let cancelled = false;
    MemoryApi.stats()
      .then((value) => {
        if (!cancelled) setStats(value);
      })
      .catch((error: unknown) => {
        if (!cancelled) setState(isMemoryDisabled(error) ? 'disabled' : 'failed');
      });
    return () => {
      cancelled = true;
    };
  }, [reloadKey]);

  useEffect(() => {
    let cancelled = false;
    setState((current) => (current === 'disabled' ? current : 'loading'));
    MemoryApi.list({ type, speaker, q: query, includeInactive, limit: PAGE_SIZE, offset })
      .then((value) => {
        if (cancelled) return;
        setPage(value);
        setState('ready');
      })
      .catch((error: unknown) => {
        if (!cancelled) setState(isMemoryDisabled(error) ? 'disabled' : 'failed');
      });
    return () => {
      cancelled = true;
    };
  }, [type, speaker, query, includeInactive, offset, reloadKey]);

  const pickType = useCallback((next: MemoryType | undefined) => {
    setType(next);
    setOffset(0);
    setSelected(null);
  }, []);

  const bounds = pageBounds(page?.total ?? 0, offset, PAGE_SIZE);
  const speakers = stats ? Object.keys(stats.speakers) : [];
  const nothingStored = state === 'ready' && stats !== null && stats.turns + stats.facts + stats.observations === 0;
  const showDetail = selected !== null;

  const list = (
    <Flex direction="column" style={{ flex: 1, minWidth: 0, minHeight: 0 }}>
      <Flex align="center" gap="2" wrap="wrap" p="3">
        <TextField.Root
          size="2"
          value={text}
          onChange={(event) => setText(event.target.value)}
          placeholder={t('memory.searchPlaceholder', { defaultValue: 'Search what was remembered' })}
          aria-label={t('memory.searchPlaceholder', { defaultValue: 'Search what was remembered' })}
          style={{ flex: '1 1 200px' }}
        >
          <TextField.Slot>
            <MaterialIcon name="search" size={16} />
          </TextField.Slot>
        </TextField.Root>
        {speakers.length > 1 && (
          <Select.Root
            size="2"
            value={speaker ?? ANY_SPEAKER}
            onValueChange={(value) => {
              setSpeaker(value === ANY_SPEAKER ? undefined : value);
              setOffset(0);
            }}
          >
            <Select.Trigger aria-label={t('memory.speaker', { defaultValue: 'Speaker' })} />
            <Select.Content>
              <Select.Item value={ANY_SPEAKER}>{t('memory.anySpeaker', { defaultValue: 'Anyone' })}</Select.Item>
              {speakers.map((name) => (
                <Select.Item key={name} value={name}>
                  {name}
                </Select.Item>
              ))}
            </Select.Content>
          </Select.Root>
        )}
        <Text as="label" size="2" color="gray">
          <Flex align="center" gap="2">
            <Switch
              size="1"
              checked={includeInactive}
              onCheckedChange={(checked) => {
                setIncludeInactive(checked);
                setOffset(0);
              }}
            />
            {t('memory.includeInactive', { defaultValue: 'Show replaced facts' })}
          </Flex>
        </Text>
      </Flex>

      <Box style={{ flex: 1, overflowY: 'auto', minHeight: 0 }} data-testid="memory-list">
        {state === 'loading' && !page && (
          <Text size="2" color="gray" as="p" style={{ padding: 'var(--space-3)' }}>
            {t('memory.loading', { defaultValue: 'Loading…' })}
          </Text>
        )}
        {page?.items.map((item) => (
          <MemoryRow key={item.id} item={item} selected={item.id === selected} onSelect={setSelected} />
        ))}
        {state === 'ready' && page && page.items.length === 0 && (
          <Text size="2" color="gray" as="p" style={{ padding: 'var(--space-4)' }} data-testid="memory-empty">
            {nothingStored
              ? t('memory.emptyAll', {
                  defaultValue: 'Nothing has been remembered yet. Chat with the assistant and it will appear here.',
                })
              : t('memory.emptyFiltered', { defaultValue: 'No memories match these filters.' })}
          </Text>
        )}
      </Box>

      {page && page.total > 0 && (
        <Flex align="center" justify="between" p="2" style={{ borderTop: '1px solid var(--olive-3)' }}>
          <Text size="1" color="gray">
            {t('memory.range', {
              from: bounds.from,
              to: bounds.to,
              total: page.total,
              defaultValue: `${bounds.from}–${bounds.to} of ${page.total}`,
            })}
          </Text>
          <Flex gap="1">
            <IconButton
              variant="ghost"
              color="gray"
              size="1"
              disabled={bounds.prev === null}
              onClick={() => bounds.prev !== null && setOffset(bounds.prev)}
              aria-label={t('memory.prevPage', { defaultValue: 'Previous page' })}
            >
              <MaterialIcon name="chevron_left" size={18} />
            </IconButton>
            <IconButton
              variant="ghost"
              color="gray"
              size="1"
              disabled={bounds.next === null}
              onClick={() => bounds.next !== null && setOffset(bounds.next)}
              aria-label={t('memory.nextPage', { defaultValue: 'Next page' })}
            >
              <MaterialIcon name="chevron_right" size={18} />
            </IconButton>
          </Flex>
        </Flex>
      )}
    </Flex>
  );

  return (
    <Flex direction="column" style={{ height: '100%', minHeight: 0 }} data-testid="memory-page">
      <Flex
        align="center"
        justify="between"
        gap="3"
        style={{
          ...HEADER_STYLE,
          padding: isMobile ? `0 var(--space-2) 0 ${MOBILE_HAMBURGER_GUTTER_PX}px` : '0 var(--space-3)',
        }}
      >
        <Flex align="center" gap="2" style={{ minWidth: 0 }}>
          <SidebarExpandButton placement="inline" />
          <h1
            style={{
              margin: 0,
              fontSize: 'var(--font-size-2)',
              fontWeight: 'var(--font-weight-medium)',
              color: 'var(--slate-12)',
              whiteSpace: 'nowrap',
            }}
          >
            {t('nav.memory', { defaultValue: 'Memory' })}
          </h1>
        </Flex>
        <Flex align="center" gap="2">
          <SegmentedControl.Root size="1" value={view} onValueChange={(value) => setView(value as View)}>
            <SegmentedControl.Item value="list">{t('memory.view.list', { defaultValue: 'List' })}</SegmentedControl.Item>
            <SegmentedControl.Item value="graph">
              {t('memory.view.graph', { defaultValue: 'Graph' })}
            </SegmentedControl.Item>
          </SegmentedControl.Root>
          <Button variant="ghost" size="1" color="gray" onClick={() => setReloadKey((n) => n + 1)}>
            <MaterialIcon name="refresh" size={14} />
            {t('action.refresh')}
          </Button>
        </Flex>
      </Flex>

      {state === 'disabled' && (
        <Box p="4" data-testid="memory-disabled">
          <Callout.Root color="gray">
            <Callout.Text>
              {t('memory.disabled', { defaultValue: 'Memory is not turned on for this deployment.' })}
            </Callout.Text>
          </Callout.Root>
        </Box>
      )}

      {state === 'failed' && (
        <Box p="4" data-testid="memory-failed">
          <Callout.Root color="red">
            <Callout.Text>{t('memory.loadFailed', { defaultValue: "Couldn't load memory. Try refresh." })}</Callout.Text>
          </Callout.Root>
        </Box>
      )}

      {state !== 'disabled' && state !== 'failed' && (
        <Flex direction="column" style={{ flex: 1, minHeight: 0 }}>
          <Box p="3" pb="0">
            <Text size="2" color="gray" as="p" style={{ margin: '0 0 var(--space-3) 0' }}>
              {t('memory.intro', {
                defaultValue: 'What the assistant has kept from your conversations. This page only shows it.',
              })}
            </Text>
            {stats && <StatCards stats={stats} active={type} onPick={pickType} />}
          </Box>
          <Flex style={{ flex: 1, minHeight: 0, position: 'relative' }}>
            {!(isMobile && showDetail) &&
              (view === 'list' ? (
                list
              ) : (
                <MemoryGraphView selectedId={selected} onSelect={setSelected} reloadKey={reloadKey} />
              ))}
            {showDetail && (
              <Box
                style={{
                  width: isMobile ? '100%' : 380,
                  flexShrink: 0,
                  borderLeft: isMobile ? 'none' : '1px solid var(--olive-3)',
                  overflowY: 'auto',
                  // Over the graph, not beside it: the canvas keeps its width, so the
                  // picture does not shrink every time a node is opened.
                  ...(view === 'graph' && !isMobile
                    ? { position: 'absolute', top: 0, right: 0, bottom: 0, background: 'var(--color-background)', zIndex: 5 }
                    : {}),
                }}
              >
                <MemoryDetail memoryId={selected} onClose={() => setSelected(null)} onSelect={setSelected} />
              </Box>
            )}
          </Flex>
        </Flex>
      )}
    </Flex>
  );
}
