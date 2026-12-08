'use client';

import { Badge, Flex, Text } from '@radix-ui/themes';
import { useTranslation } from 'react-i18next';
import { TYPE_COLOR, TYPE_FALLBACK_LABEL, formatMemoryDate } from '../format';
import type { MemoryItem } from '../types';

/** The kind of a memory as a coloured chip. */
export function TypeBadge({ type }: { type: MemoryItem['type'] }) {
  const { t } = useTranslation();
  return (
    <Badge size="1" color={TYPE_COLOR[type]} variant="soft" style={{ flexShrink: 0 }}>
      {t(`memory.type.${type}`, { defaultValue: TYPE_FALLBACK_LABEL[type] })}
    </Badge>
  );
}

interface MemoryRowProps {
  item: MemoryItem;
  selected: boolean;
  onSelect: (id: string) => void;
}

export function MemoryRow({ item, selected, onSelect }: MemoryRowProps) {
  const { t, i18n } = useTranslation();
  const meta = [formatMemoryDate(item.date, i18n.language), item.speaker].filter(Boolean).join(' · ');
  return (
    <button
      type="button"
      onClick={() => onSelect(item.id)}
      aria-pressed={selected}
      data-testid="memory-row"
      style={{
        all: 'unset',
        boxSizing: 'border-box',
        display: 'block',
        width: '100%',
        cursor: 'pointer',
        padding: 'var(--space-3)',
        borderBottom: '1px solid var(--olive-3)',
        background: selected ? 'var(--accent-a3)' : 'transparent',
      }}
    >
      <Flex direction="column" gap="1">
        <Flex align="center" gap="2" wrap="wrap">
          <TypeBadge type={item.type} />
          {item.status && item.status !== 'active' && (
            <Badge size="1" color="amber" variant="soft">
              {t(`memory.status.${item.status}`, { defaultValue: item.status })}
            </Badge>
          )}
          {item.proof_count != null && (
            <Text size="1" color="gray">
              {t('memory.proofCount', { count: item.proof_count, defaultValue: `from ${item.proof_count} facts` })}
            </Text>
          )}
          {item.suspicious && (
            <Badge size="1" color="red" variant="soft">
              {t('memory.suspicious', { defaultValue: 'Flagged' })}
            </Badge>
          )}
          <Text size="1" color="gray" style={{ marginLeft: 'auto' }}>
            {meta}
          </Text>
        </Flex>
        <Text size="2" style={{ color: 'var(--slate-12)', overflowWrap: 'anywhere', whiteSpace: 'pre-wrap' }}>
          {item.text}
        </Text>
        {item.entities.length > 0 && (
          <Flex gap="1" wrap="wrap">
            {item.entities.map((name) => (
              <Badge key={name} size="1" color="gray" variant="outline">
                {name}
              </Badge>
            ))}
          </Flex>
        )}
      </Flex>
    </button>
  );
}
