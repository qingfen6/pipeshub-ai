'use client';

import { Flex, Text } from '@radix-ui/themes';
import { useTranslation } from 'react-i18next';
import { TYPE_COLOR, TYPE_FALLBACK_LABEL } from '../format';
import type { MemoryStats, MemoryType } from '../types';

interface StatCardsProps {
  stats: MemoryStats;
  active: MemoryType | undefined;
  /** Picking a kind filters the list to it; picking it again clears the filter. */
  onPick: (type: MemoryType | undefined) => void;
}

const CARDS: { type: MemoryType; count: (s: MemoryStats) => number }[] = [
  { type: 'observation', count: (s) => s.observations },
  { type: 'fact', count: (s) => s.facts },
  { type: 'turn', count: (s) => s.turns },
];

export function StatCards({ stats, active, onPick }: StatCardsProps) {
  const { t } = useTranslation();
  return (
    <Flex gap="3" wrap="wrap" data-testid="memory-stats">
      {CARDS.map(({ type, count }) => (
        <button
          key={type}
          type="button"
          onClick={() => onPick(active === type ? undefined : type)}
          aria-pressed={active === type}
          style={{
            all: 'unset',
            cursor: 'pointer',
            boxSizing: 'border-box',
            minWidth: 140,
            flex: '1 1 140px',
            padding: 'var(--space-3)',
            borderRadius: 'var(--radius-3)',
            border: `1px solid ${active === type ? `var(--${TYPE_COLOR[type]}-8)` : 'var(--olive-4)'}`,
            background: active === type ? `var(--${TYPE_COLOR[type]}-a3)` : 'transparent',
          }}
        >
          <Text size="1" color="gray" as="div">
            {t(`memory.stats.${type}`, { defaultValue: `${TYPE_FALLBACK_LABEL[type]}s` })}
          </Text>
          <Text size="6" weight="medium" as="div" style={{ color: 'var(--slate-12)' }}>
            {count(stats)}
          </Text>
        </button>
      ))}
      <Flex
        direction="column"
        style={{
          minWidth: 140,
          flex: '1 1 140px',
          padding: 'var(--space-3)',
          borderRadius: 'var(--radius-3)',
          border: '1px solid var(--olive-4)',
        }}
      >
        <Text size="1" color="gray">
          {t('memory.stats.entities', { defaultValue: 'Entities' })}
        </Text>
        <Text size="6" weight="medium" style={{ color: 'var(--slate-12)' }}>
          {stats.entities}
        </Text>
      </Flex>
    </Flex>
  );
}
